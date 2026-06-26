"""``LearnerService`` gRPC servicer, ported from lerobot ``rl/learner_service.py``.

The learner runs this servicer; the actor is the client. It:
  - StreamParameters: pushes the freshest policy weights to the actor on a fixed
    cadence (``seconds_between_pushes``);
  - SendTransitions / SendInteractions: reassembles chunked streams from the actor
    into the learner-side queues;
  - Ready: connection handshake.

Threads-mode only: queues are ``queue.Queue`` and the shutdown signal is a
``threading.Event`` (the user config uses ``concurrency=threads``).
"""

from __future__ import annotations

import logging
import time
from queue import Queue
from threading import Event

from . import services_pb2, services_pb2_grpc
from .queue import get_last_item_from_queue
from .utils import receive_bytes_in_chunks, send_bytes_in_chunks

MAX_WORKERS = 3  # StreamParameters + SendTransitions + SendInteractions
SHUTDOWN_TIMEOUT = 10


class LearnerService(services_pb2_grpc.LearnerServiceServicer):
    """gRPC service implementation run by the learner.

    Args:
        shutdown_event: set to stop all streaming loops.
        parameters_queue: holds serialized weight blobs to push to the actor.
        seconds_between_pushes: minimum interval between parameter pushes.
        transition_queue: receives reassembled transition payloads from the actor.
        interaction_message_queue: receives reassembled interaction payloads.
        queue_get_timeout: blocking timeout when pulling from ``parameters_queue``.
    """

    def __init__(
        self,
        shutdown_event: Event,
        parameters_queue: Queue,
        seconds_between_pushes: float,
        transition_queue: Queue,
        interaction_message_queue: Queue,
        queue_get_timeout: float = 0.001,
    ):
        self.shutdown_event = shutdown_event
        self.parameters_queue = parameters_queue
        self.seconds_between_pushes = seconds_between_pushes
        self.transition_queue = transition_queue
        self.interaction_message_queue = interaction_message_queue
        self.queue_get_timeout = queue_get_timeout

    def StreamParameters(self, request, context):  # noqa: N802
        logging.info("[LEARNER] Received request to stream parameters to the Actor")

        last_push_time = 0.0
        while not self.shutdown_event.is_set():
            time_since_last_push = time.time() - last_push_time
            if time_since_last_push < self.seconds_between_pushes:
                self.shutdown_event.wait(self.seconds_between_pushes - time_since_last_push)
                continue

            buffer = get_last_item_from_queue(
                self.parameters_queue, block=True, timeout=self.queue_get_timeout
            )
            if buffer is None:
                continue

            logging.info("[LEARNER] Push parameters to the Actor")
            yield from send_bytes_in_chunks(
                buffer,
                services_pb2.Parameters,
                log_prefix="[LEARNER] Sending parameters",
                silent=True,
            )
            last_push_time = time.time()
            logging.info("[LEARNER] Parameters sent")

        logging.info("[LEARNER] Stream parameters finished")
        return services_pb2.Empty()

    def SendTransitions(self, request_iterator, _context):  # noqa: N802
        logging.info("[LEARNER] Received request to receive transitions from the Actor")
        receive_bytes_in_chunks(
            request_iterator,
            self.transition_queue,
            self.shutdown_event,
            log_prefix="[LEARNER] transitions",
        )
        logging.debug("[LEARNER] Finished receiving transitions")
        return services_pb2.Empty()

    def SendInteractions(self, request_iterator, _context):  # noqa: N802
        logging.info("[LEARNER] Received request to receive interactions from the Actor")
        receive_bytes_in_chunks(
            request_iterator,
            self.interaction_message_queue,
            self.shutdown_event,
            log_prefix="[LEARNER] interactions",
        )
        logging.debug("[LEARNER] Finished receiving interactions")
        return services_pb2.Empty()

    def Ready(self, request, context):  # noqa: N802
        return services_pb2.Empty()
