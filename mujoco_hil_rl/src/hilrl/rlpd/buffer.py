"""Replay buffer (DRQ) ported from LeRobot's ``rl/buffer.py``.

Standalone version: NO ``lerobot.datasets`` dependency. The LeRobot
``from_lerobot_dataset`` / ``to_lerobot_dataset`` paths are dropped and replaced
with a self-contained ``save_pt`` / ``from_pt`` pair using the shared ``demos.pt``
schema (see ``DEMOS_FORMAT_VERSION``).

Key features kept verbatim from LeRobot:
  - lazy tensor allocation on first ``add``;
  - ``_lock`` thread safety;
  - ``optimize_memory`` next_state indexing (next_state[i] = state[i+1]);
  - DRQ ``random_shift`` augmentation (``torch.compile``'d, batched across image keys);
  - async prefetch ``get_iterator`` (queue maxsize 2);
  - ``concatenate_batch_transitions``;
  - ``episode_ends`` tracking.

Added for this repo:
  - uint8 internal image storage (4x RAM saving, lossless for uint8-derived pixels);
  - ``save_pt`` / ``from_pt`` round-trip on the frozen ``demos.pt`` schema;
  - fail-fast dtype/range assertion in ``add`` (images must be float in [0, 1]);
  - ``check_nan_in_transition`` util (ported from learner.py).
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812

from ..core.constants import ACTION, DISCRETE_PENALTY, OBS_IMAGE
from ..core.types import BatchTransition

DEMOS_FORMAT_VERSION = 1


def random_crop_vectorized(images: torch.Tensor, output_size: tuple) -> torch.Tensor:
    """
    Perform a per-image random crop over a batch of images in a vectorized way.
    """
    B, C, H, W = images.shape  # noqa: N806
    crop_h, crop_w = output_size

    if crop_h > H or crop_w > W:
        raise ValueError(
            f"Requested crop size ({crop_h}, {crop_w}) is bigger than the image size ({H}, {W})."
        )

    tops = torch.randint(0, H - crop_h + 1, (B,), device=images.device)
    lefts = torch.randint(0, W - crop_w + 1, (B,), device=images.device)

    rows = torch.arange(crop_h, device=images.device).unsqueeze(0) + tops.unsqueeze(1)
    cols = torch.arange(crop_w, device=images.device).unsqueeze(0) + lefts.unsqueeze(1)

    rows = rows.unsqueeze(2).expand(-1, -1, crop_w)  # (B, crop_h, crop_w)
    cols = cols.unsqueeze(1).expand(-1, crop_h, -1)  # (B, crop_h, crop_w)

    images_hwcn = images.permute(0, 2, 3, 1)  # (B, H, W, C)

    # Gather pixels
    cropped_hwcn = images_hwcn[torch.arange(B, device=images.device).view(B, 1, 1), rows, cols, :]
    # cropped_hwcn => (B, crop_h, crop_w, C)

    cropped = cropped_hwcn.permute(0, 3, 1, 2)  # (B, C, crop_h, crop_w)
    return cropped


def random_shift(images: torch.Tensor, pad: int = 4):
    """Vectorized random shift, imgs: (B,C,H,W), pad: #pixels"""
    _, _, h, w = images.shape
    images = F.pad(input=images, pad=(pad, pad, pad, pad), mode="replicate")
    return random_crop_vectorized(images=images, output_size=(h, w))


def check_nan_in_transition(
    observations: dict[str, torch.Tensor],
    actions: torch.Tensor,
    next_state: dict[str, torch.Tensor],
    raise_error: bool = False,
) -> bool:
    """
    Check for NaN values in transition data. Ported from lerobot ``learner.py``.

    Args:
        observations: Dictionary of observation tensors
        actions: Action tensor
        next_state: Dictionary of next state tensors
        raise_error: If True, raises ValueError when NaN is detected

    Returns:
        bool: True if NaN values were detected, False otherwise
    """
    nan_detected = False

    for key, tensor in observations.items():
        if torch.isnan(tensor).any():
            nan_detected = True
            if raise_error:
                raise ValueError(f"NaN detected in observations[{key}]")

    for key, tensor in next_state.items():
        if torch.isnan(tensor).any():
            nan_detected = True
            if raise_error:
                raise ValueError(f"NaN detected in next_state[{key}]")

    if torch.isnan(actions).any():
        nan_detected = True
        if raise_error:
            raise ValueError("NaN detected in actions")

    return nan_detected


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        device: str = "cuda:0",
        state_keys: Sequence[str] | None = None,
        image_augmentation_function: Callable | None = None,
        use_drq: bool = True,
        storage_device: str = "cpu",
        optimize_memory: bool = False,
        store_images_uint8: bool = True,
    ):
        """
        Replay buffer for storing transitions.

        It will allocate tensors on the specified device, when the first transition is added.
        NOTE: If you encounter memory issues, you can try to use the ``optimize_memory`` flag
        to save memory or use the ``storage_device`` flag to store the buffer on a different device.

        Args:
            capacity (int): Maximum number of transitions to store in the buffer.
            device (str): The device where the tensors will be moved when sampling.
            state_keys (list[str]): The list of keys that appear in ``state`` and ``next_state``.
            image_augmentation_function (Callable | None): A function that takes a batch of images
                and returns a batch of augmented images. If None, a default augmentation is used.
            use_drq (bool): Whether to use the default DRQ image augmentation when sampling.
            storage_device: The device where the data will be stored. "cpu" saves GPU memory.
            optimize_memory (bool): If True, optimizes memory by not storing duplicate next_states
                when they can be derived from states (next_state[i] = state[i+1]).
            store_images_uint8 (bool): If True, image observations (keys starting with
                ``observation.image``) are stored internally as uint8 in [0, 255] (4x RAM saving).
                Input images arrive float in [0, 1]; they are multiplied by 255 and rounded on add,
                and converted back to float [0, 1] in ``sample`` before DRQ augmentation.
        """
        if capacity <= 0:
            raise ValueError("Capacity must be greater than 0.")

        self.capacity = capacity
        self.device = device
        self.storage_device = storage_device
        self.position = 0
        self.size = 0
        self.initialized = False
        self.optimize_memory = optimize_memory
        self.store_images_uint8 = store_images_uint8
        self._lock = threading.Lock()

        # Track episode boundaries for memory optimization
        self.episode_ends = torch.zeros(capacity, dtype=torch.bool, device=storage_device)

        # Sparse side-store: when optimize_memory=True, episode-boundary transitions
        # (done=True or truncated=True) need their true next_state preserved because
        # the next slot in the ring buffer belongs to the next episode, not the actual
        # successor state.  Keyed by buffer position (int), values are per-key tensors
        # stored on storage_device (allocated lazily on first boundary add).
        self._boundary_next_states: dict[int, dict[str, torch.Tensor]] = {}

        # If no state_keys provided, default to an empty list
        self.state_keys = list(state_keys) if state_keys is not None else []

        self.image_augmentation_function = image_augmentation_function

        if image_augmentation_function is None:
            base_function = functools.partial(random_shift, pad=4)
            self.image_augmentation_function = torch.compile(base_function)
        self.use_drq = use_drq

    # ------------------------------------------------------------------ #
    # Image dtype helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _is_image_key(key: str) -> bool:
        return key.startswith(OBS_IMAGE)

    def _image_storage_dtype(self, key: str) -> torch.dtype:
        if self.store_images_uint8 and self._is_image_key(key):
            return torch.uint8
        return torch.float32

    def _to_storage_image(self, x: torch.Tensor) -> torch.Tensor:
        """float [0,1] -> uint8 [0,255] (lossless for uint8-derived pixels)."""
        return (x * 255.0).round().clamp(0, 255).to(torch.uint8)

    def _from_storage_image(self, x: torch.Tensor) -> torch.Tensor:
        """uint8 [0,255] -> float [0,1]."""
        return x.to(torch.float32) / 255.0

    def _initialize_storage(
        self,
        state: dict[str, torch.Tensor],
        action: torch.Tensor,
        complementary_info: dict[str, torch.Tensor] | None = None,
    ):
        """Initialize the storage tensors based on the first transition."""
        state_shapes = {key: val.squeeze(0).shape for key, val in state.items()}
        action_shape = action.squeeze(0).shape

        self.states = {
            key: torch.empty(
                (self.capacity, *shape),
                dtype=self._image_storage_dtype(key),
                device=self.storage_device,
            )
            for key, shape in state_shapes.items()
        }
        self.actions = torch.empty((self.capacity, *action_shape), device=self.storage_device)
        self.rewards = torch.empty((self.capacity,), device=self.storage_device)

        if not self.optimize_memory:
            # Standard approach: store states and next_states separately
            self.next_states = {
                key: torch.empty(
                    (self.capacity, *shape),
                    dtype=self._image_storage_dtype(key),
                    device=self.storage_device,
                )
                for key, shape in state_shapes.items()
            }
        else:
            # Memory-optimized approach: next_states is just a reference to states.
            self.next_states = self.states

        self.dones = torch.empty((self.capacity,), dtype=torch.bool, device=self.storage_device)
        self.truncateds = torch.empty((self.capacity,), dtype=torch.bool, device=self.storage_device)

        # Initialize storage for complementary_info. Keys are FROZEN at the first add().
        self.has_complementary_info = complementary_info is not None
        self.complementary_info_keys = []
        self.complementary_info = {}

        if self.has_complementary_info:
            self.complementary_info_keys = list(complementary_info.keys())
            for key, value in complementary_info.items():
                if isinstance(value, torch.Tensor):
                    value_shape = value.squeeze(0).shape
                    self.complementary_info[key] = torch.empty(
                        (self.capacity, *value_shape), device=self.storage_device
                    )
                elif isinstance(value, (int | float)):
                    self.complementary_info[key] = torch.empty((self.capacity,), device=self.storage_device)
                else:
                    raise ValueError(f"Unsupported type {type(value)} for complementary_info[{key}]")

        self.initialized = True

    def __len__(self):
        return self.size

    def _assert_image_range(self, state: dict[str, torch.Tensor]) -> None:
        """Cheap fail-fast check: image obs must be float in [0, 1]."""
        for key, val in state.items():
            if not self._is_image_key(key):
                continue
            if not torch.is_floating_point(val):
                raise ValueError(
                    f"Image obs '{key}' must be a float tensor in [0, 1], got dtype {val.dtype}."
                )
            vmin = float(val.min())
            vmax = float(val.max())
            if vmin < -1e-4 or vmax > 1.0 + 1e-4:
                raise ValueError(
                    f"Image obs '{key}' out of range [0, 1]: min={vmin:.4f}, max={vmax:.4f}."
                )

    def add(
        self,
        state: dict[str, torch.Tensor],
        action: torch.Tensor,
        reward: float,
        next_state: dict[str, torch.Tensor],
        done: bool,
        truncated: bool,
        complementary_info: dict[str, torch.Tensor] | None = None,
    ):
        """Saves a transition, ensuring tensors are stored on the designated storage device."""
        # Cheap dtype/range assertion (outside the lock; reads only).
        self._assert_image_range(state)
        self._assert_image_range(next_state)

        with self._lock:
            if not self.initialized:
                self._initialize_storage(state=state, action=action, complementary_info=complementary_info)

            is_boundary = bool(done) or bool(truncated)
            boundary_ns: dict[str, torch.Tensor] = {}

            for key in self.states:
                s_val = state[key].squeeze(dim=0)
                if self.store_images_uint8 and self._is_image_key(key):
                    s_val = self._to_storage_image(s_val)
                self.states[key][self.position].copy_(s_val)

                if not self.optimize_memory:
                    ns_val = next_state[key].squeeze(dim=0)
                    if self.store_images_uint8 and self._is_image_key(key):
                        ns_val = self._to_storage_image(ns_val)
                    self.next_states[key][self.position].copy_(ns_val)
                elif is_boundary:
                    # Sparse side-store: preserve true next_state for this boundary
                    # transition so sample() can return the correct value instead of
                    # leaking the first obs of the next episode.
                    ns_val = next_state[key].squeeze(dim=0)
                    if self.store_images_uint8 and self._is_image_key(key):
                        ns_val = self._to_storage_image(ns_val)
                    boundary_ns[key] = ns_val.to(self.storage_device)

            if self.optimize_memory and is_boundary:
                self._boundary_next_states[self.position] = boundary_ns
            elif self.optimize_memory and self.position in self._boundary_next_states:
                # Slot is being overwritten by a non-boundary transition; drop stale entry.
                del self._boundary_next_states[self.position]

            self.actions[self.position].copy_(action.squeeze(dim=0))
            self.rewards[self.position] = reward
            self.dones[self.position] = done
            self.truncateds[self.position] = truncated
            self.episode_ends[self.position] = is_boundary

            if complementary_info is not None and self.has_complementary_info:
                for key in self.complementary_info_keys:
                    if key in complementary_info:
                        value = complementary_info[key]
                        if isinstance(value, torch.Tensor):
                            self.complementary_info[key][self.position].copy_(value.squeeze(dim=0))
                        elif isinstance(value, (int | float)):
                            self.complementary_info[key][self.position] = value

            self.position = (self.position + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> BatchTransition:
        """Sample a random batch of transitions and collate them into batched tensors."""
        if not self.initialized:
            raise RuntimeError("Cannot sample from an empty buffer. Add transitions first.")

        with self._lock:
            batch_size = min(batch_size, self.size)
            high = max(0, self.size - 1) if self.optimize_memory and self.size < self.capacity else self.size

            idx = torch.randint(low=0, high=high, size=(batch_size,), device=self.storage_device)

            image_keys = [k for k in self.states if k.startswith(OBS_IMAGE)] if self.use_drq else []

            batch_state = {}
            batch_next_state = {}

            for key in self.states:
                s = self.states[key][idx].to(self.device)
                if self.store_images_uint8 and self._is_image_key(key):
                    s = self._from_storage_image(s)
                batch_state[key] = s

                if not self.optimize_memory:
                    ns = self.next_states[key][idx].to(self.device)
                else:
                    # Default: next_state[i] = state[i+1] (ring-buffer indexing).
                    next_idx = (idx + 1) % self.capacity
                    ns = self.states[key][next_idx].clone().to(self.device)
                    # Override for episode-boundary indices: use the true next_state
                    # that was stashed in _boundary_next_states at add() time to
                    # prevent leaking the first obs of the subsequent episode.
                    for pos_in_batch, buf_idx in enumerate(idx.tolist()):
                        if buf_idx in self._boundary_next_states:
                            true_ns = self._boundary_next_states[buf_idx][key].to(self.device)
                            ns[pos_in_batch] = true_ns
                if self.store_images_uint8 and self._is_image_key(key):
                    ns = self._from_storage_image(ns)
                batch_next_state[key] = ns

            batch_actions = self.actions[idx].to(self.device)
            batch_rewards = self.rewards[idx].to(self.device)
            batch_dones = self.dones[idx].to(self.device).float()
            batch_truncateds = self.truncateds[idx].to(self.device).float()

            batch_complementary_info = None
            if self.has_complementary_info:
                batch_complementary_info = {}
                for key in self.complementary_info_keys:
                    batch_complementary_info[key] = self.complementary_info[key][idx].to(self.device)

        if self.use_drq and image_keys:
            # Concatenate all images from state and next_state, augment once, then split back.
            all_images = []
            for key in image_keys:
                all_images.append(batch_state[key])
                all_images.append(batch_next_state[key])

            all_images_tensor = torch.cat(all_images, dim=0)
            augmented_images = self.image_augmentation_function(all_images_tensor)

            for i, key in enumerate(image_keys):
                batch_state[key] = augmented_images[i * 2 * batch_size : (i * 2 + 1) * batch_size]
                batch_next_state[key] = augmented_images[(i * 2 + 1) * batch_size : (i + 1) * 2 * batch_size]

        return BatchTransition(
            state=batch_state,
            action=batch_actions,
            reward=batch_rewards,
            next_state=batch_next_state,
            done=batch_dones,
            truncated=batch_truncateds,
            complementary_info=batch_complementary_info,
        )

    def get_iterator(
        self,
        batch_size: int,
        async_prefetch: bool = True,
        queue_size: int = 2,
    ):
        """
        Creates an infinite iterator that yields batches of transitions.
        Will automatically restart when internal iterator is exhausted.
        """
        while True:
            if async_prefetch:
                iterator = self._get_async_iterator(queue_size=queue_size, batch_size=batch_size)
            else:
                iterator = self._get_naive_iterator(batch_size=batch_size, queue_size=queue_size)

            with suppress(StopIteration):
                yield from iterator

    def _get_async_iterator(self, batch_size: int, queue_size: int = 2):
        """
        Create an iterator that continuously yields prefetched batches in a
        background thread.
        """
        import queue
        import threading

        data_queue: queue.Queue = queue.Queue(maxsize=queue_size)
        shutdown_event = threading.Event()

        def producer() -> None:
            while not shutdown_event.is_set():
                try:
                    batch = self.sample(batch_size)
                    data_queue.put(batch, block=True, timeout=0.5)
                except queue.Full:
                    continue
                except Exception:
                    shutdown_event.set()

        producer_thread = threading.Thread(target=producer, daemon=True)
        producer_thread.start()

        try:
            while not shutdown_event.is_set():
                try:
                    yield data_queue.get(block=True)
                except Exception:
                    if shutdown_event.is_set():
                        break
        finally:
            shutdown_event.set()
            while not data_queue.empty():
                _ = data_queue.get_nowait()
            producer_thread.join(timeout=1.0)

    def _get_naive_iterator(self, batch_size: int, queue_size: int = 2):
        """Creates a simple non-threaded iterator that yields batches."""
        import collections

        queue = collections.deque()

        def enqueue(n):
            for _ in range(n):
                data = self.sample(batch_size)
                queue.append(data)

        enqueue(queue_size)
        while queue:
            yield queue.popleft()
            enqueue(1)

    # ------------------------------------------------------------------ #
    # demos.pt I/O (replaces from/to_lerobot_dataset)
    # ------------------------------------------------------------------ #
    def save_pt(self, path: str | Path) -> None:
        """Serialize the buffer's transitions to a ``demos.pt`` file.

        The on-disk schema (``DEMOS_FORMAT_VERSION == 1``)::

            {"format_version": 1,
             "states": {key: Tensor(N,...)},        # images uint8 (N,3,H,W) [0,255], state float32
             "actions": Tensor(N,4) float32,
             "rewards": Tensor(N,) float32,
             "dones": Tensor(N,) bool,
             "truncateds": Tensor(N,) bool,
             "next_states": {key: Tensor(N,...)},   # explicit (no index trick), same dtypes
             "complementary_info": {"discrete_penalty": Tensor(N,) float32,
                                    "is_intervention": Tensor(N,) bool}}
        """
        if self.size == 0:
            raise ValueError("The replay buffer is empty. Cannot save to demos.pt.")

        with self._lock:
            # Logical -> physical index map (oldest first).
            order = [(self.position - self.size + i) % self.capacity for i in range(self.size)]
            order_idx = torch.tensor(order, dtype=torch.long, device=self.storage_device)

            states: dict[str, torch.Tensor] = {}
            next_states: dict[str, torch.Tensor] = {}
            for key in self.states:
                s = self.states[key][order_idx]
                if self._is_image_key(key):
                    # Store uint8 [0,255] on disk.
                    s = s if s.dtype == torch.uint8 else self._to_storage_image(s)
                states[key] = s.cpu().clone()

                if not self.optimize_memory:
                    ns = self.next_states[key][order_idx]
                else:
                    next_idx = (order_idx + 1) % self.capacity
                    ns = self.states[key][next_idx]
                if self._is_image_key(key):
                    ns = ns if ns.dtype == torch.uint8 else self._to_storage_image(ns)
                next_states[key] = ns.cpu().clone()

            actions = self.actions[order_idx].cpu().to(torch.float32).clone()
            rewards = self.rewards[order_idx].cpu().to(torch.float32).clone()
            dones = self.dones[order_idx].cpu().to(torch.bool).clone()
            truncateds = self.truncateds[order_idx].cpu().to(torch.bool).clone()

            comp: dict[str, torch.Tensor] = {}
            if self.has_complementary_info:
                for key in self.complementary_info_keys:
                    t = self.complementary_info[key][order_idx].cpu()
                    # is_intervention is logically bool; everything else float32.
                    if key == "is_intervention":
                        t = t.to(torch.bool)
                    else:
                        t = t.to(torch.float32)
                    comp[key] = t.clone()

        payload = {
            "format_version": DEMOS_FORMAT_VERSION,
            "states": states,
            "actions": actions,
            "rewards": rewards,
            "dones": dones,
            "truncateds": truncateds,
            "next_states": next_states,
            "complementary_info": comp,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def from_pt(
        cls,
        path: str | Path,
        device: str = "cuda:0",
        capacity: int | None = None,
        image_augmentation_function: Callable | None = None,
        use_drq: bool = True,
        storage_device: str = "cpu",
        optimize_memory: bool = False,
        store_images_uint8: bool = True,
    ) -> "ReplayBuffer":
        """Build a ReplayBuffer from a ``demos.pt`` file (schema v1)."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        fmt = payload.get("format_version")
        if fmt != DEMOS_FORMAT_VERSION:
            raise ValueError(f"Unsupported demos.pt format_version {fmt} (expected {DEMOS_FORMAT_VERSION}).")

        states = payload["states"]
        next_states = payload["next_states"]
        actions = payload["actions"]
        rewards = payload["rewards"]
        dones = payload["dones"]
        truncateds = payload["truncateds"]
        comp = payload.get("complementary_info") or {}

        n = actions.shape[0]
        if capacity is None:
            capacity = n
        if capacity < n:
            raise ValueError(
                f"capacity ({capacity}) must be >= number of transitions in demos.pt ({n})."
            )

        state_keys = list(states.keys())
        buf = cls(
            capacity=capacity,
            device=device,
            state_keys=state_keys,
            image_augmentation_function=image_augmentation_function,
            use_drq=use_drq,
            storage_device=storage_device,
            optimize_memory=optimize_memory,
            store_images_uint8=store_images_uint8,
        )

        for i in range(n):
            state = {}
            next_state = {}
            for key in state_keys:
                s = states[key][i].unsqueeze(0)
                ns = next_states[key][i].unsqueeze(0)
                if buf._is_image_key(key):
                    # Disk holds uint8 [0,255]; add() expects float [0,1].
                    s = s.to(torch.float32) / 255.0
                    ns = ns.to(torch.float32) / 255.0
                state[key] = s
                next_state[key] = ns

            complementary_info = None
            if comp:
                complementary_info = {}
                for key, t in comp.items():
                    complementary_info[key] = t[i].unsqueeze(0)

            buf.add(
                state=state,
                action=actions[i].unsqueeze(0),
                reward=float(rewards[i].item()),
                next_state=next_state,
                done=bool(dones[i].item()),
                truncated=bool(truncateds[i].item()),
                complementary_info=complementary_info,
            )

        return buf


def concatenate_batch_transitions(
    left_batch_transitions: BatchTransition, right_batch_transition: BatchTransition
) -> BatchTransition:
    """
    Concatenates two BatchTransition objects into one along dim 0.

    Modifies and returns ``left_batch_transitions`` in place.
    """
    left_batch_transitions["state"] = {
        key: torch.cat(
            [left_batch_transitions["state"][key], right_batch_transition["state"][key]],
            dim=0,
        )
        for key in left_batch_transitions["state"]
    }

    left_batch_transitions[ACTION] = torch.cat(
        [left_batch_transitions[ACTION], right_batch_transition[ACTION]], dim=0
    )
    left_batch_transitions["reward"] = torch.cat(
        [left_batch_transitions["reward"], right_batch_transition["reward"]], dim=0
    )

    left_batch_transitions["next_state"] = {
        key: torch.cat(
            [left_batch_transitions["next_state"][key], right_batch_transition["next_state"][key]],
            dim=0,
        )
        for key in left_batch_transitions["next_state"]
    }

    left_batch_transitions["done"] = torch.cat(
        [left_batch_transitions["done"], right_batch_transition["done"]], dim=0
    )
    left_batch_transitions["truncated"] = torch.cat(
        [left_batch_transitions["truncated"], right_batch_transition["truncated"]],
        dim=0,
    )

    left_info = left_batch_transitions.get("complementary_info")
    right_info = right_batch_transition.get("complementary_info")

    if right_info is not None:
        if left_info is None:
            left_batch_transitions["complementary_info"] = right_info
        else:
            for key in right_info:
                if key in left_info:
                    left_info[key] = torch.cat([left_info[key], right_info[key]], dim=0)
                else:
                    left_info[key] = right_info[key]

    return left_batch_transitions


# Discrete-penalty key re-exported for convenience (frozen complementary_info sub-key).
__all__ = [
    "ReplayBuffer",
    "concatenate_batch_transitions",
    "check_nan_in_transition",
    "random_shift",
    "random_crop_vectorized",
    "DEMOS_FORMAT_VERSION",
    "DISCRETE_PENALTY",
]
