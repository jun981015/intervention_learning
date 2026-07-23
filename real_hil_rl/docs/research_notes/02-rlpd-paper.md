# RLPD (Ball et al., 2023, arXiv:2302.02948) — Research Note

Source: paper (arXiv abs + PDF, partially unreadable, cross-checked with ar5iv HTML rendering)
+ ground-truth verification against the official code release `github.com/ikostrikov/rlpd`
(cloned to `/tmp/rlpd_check`, commit as of 2026-07-24 default branch). All hyperparameter
claims below are verified directly against source files, not just paper text, because the
PDF extraction was unreliable — file:line citations are given for everything code-verified.

## 1. What RLPD actually is

**RLPD = vanilla SAC (Haarnoja et al. 2018) + 4 minimal, "free" modifications**, applied to
an off-policy actor-critic loop that mixes offline (prior/demo) transitions into the online
replay buffer. There is **no separate frozen BC policy and no BC loss term anywhere**. This
is the single most important fact for our integration design (see §5).

Confirmed in code, `rlpd/agents/sac/sac_learner.py:154-173`:
```python
def update_actor(self, batch):
    def actor_loss_fn(actor_params):
        dist = self.actor.apply_fn(...)
        actions = dist.sample(...)
        log_probs = dist.log_prob(actions)
        qs = self.critic.apply_fn(...)  # ensemble
        q = qs.mean(axis=0)
        actor_loss = (log_probs * self.temp.apply_fn(...) - q).mean()
        return actor_loss, {...}
```
This is the textbook SAC actor loss (`α·log π − Q`). Nothing else touches the actor. The
"offline data" never trains a separate imitation/BC network — it only ever appears as
transitions `(s, a, r, s', done)` in the training batch fed to this same SAC update.

## 2. The 4 modifications, verified against code

### (a) Symmetric 50/50 online:offline sampling
`train_finetuning.py:36`: `flags.DEFINE_float("offline_ratio", 0.5, "Offline ratio.")`
`train_finetuning.py:184-187`:
```python
online_batch = replay_buffer.sample(int(batch_size * utd_ratio * (1 - offline_ratio)))
offline_batch = ds.sample(int(batch_size * utd_ratio * offline_ratio))
```
Batches are drawn independently from two separate buffers (online replay buffer vs.
offline dataset object `ds`) and concatenated before being passed into `agent.update()`.
Default `offline_ratio=0.5`, i.e. every gradient batch is exactly half prior data, half
fresh online data, for the entire run (not annealed/scheduled). Paper reports this ratio
is robust/insensitive over a wide range and needs no tuning.

### (b) LayerNorm in the critic MLP
`rlpd/networks/mlp.py:13,32-34` — `MLP` module has `use_layer_norm: bool`; when true,
`nn.LayerNorm()` is inserted **after every hidden `Dense` layer, before the activation**,
for every hidden layer (not just the first, correcting an earlier mis-extraction from the
PDF). This is wired in only for the **critic** network (`critic_layer_norm=True` in
`configs/rlpd_config.py`), not the actor. Also present in the pixel encoder /
`pixel_multiplexer.py:48,58` and a resnet variant `mlp_resnet.py`.
Purpose (paper): prevents unbounded Q-value extrapolation on out-of-distribution
(actor-sampled) actions that are far from what's in the mixed buffer — this is what makes
naive "SAC + offline data in buffer" diverge/collapse without it. Ablations (paper §5.1,
Fig. 7) show LayerNorm is the single most load-bearing ingredient: without it, sparse-reward
Adroit tasks with expert-only data **completely fail** (0 progress).

### (c) Large critic ensemble + random-subset min (REDQ-style)
`configs/td_config.py:12`: base `num_qs = 2` (this is the default SAC/TD3 double-Q).
`configs/rlpd_config.py` (state-based RLPD) overrides:
```python
config.num_qs = 10
config.num_min_qs = 2
config.critic_layer_norm = True
```
`configs/rlpd_pixels_config.py` (pixel-based RLPD) overrides:
```python
config.num_qs = 10
config.num_min_qs = 1
config.critic_layer_norm = True
config.backup_entropy = False
```
So: **10-member critic ensemble**, and at each critic-target computation a **random subset
of size `num_min_qs`** (2 for state, 1 for pixels) is drawn (`rlpd/networks/ensemble.py:25
subsample_ensemble()`, uses `jax.random.choice(..., replace=False)`) and the **min over that
subset** is used as the bootstrap target — i.e. clipped double-Q generalized to "min over a
random K-of-N ensemble" rather than a fixed pair. This is explicitly credited to REDQ
(`https://arxiv.org/abs/2101.05982`, comment at `sac_learner.py:44`). Paper ablation:
ensembling clearly beats dropout (DroQ-style) and weight decay as a regularizer for enabling
high UTD, especially on sparse tasks.

### (d) High update-to-data (UTD) ratio
`train_finetuning.py:53`: `flags.DEFINE_integer("utd_ratio", 1, ...)` — code default is 1,
but paper's actual runs use much higher UTD (paper text/ablations reference UTD=20 for
state-based tasks as the number that, combined with LayerNorm, avoids the divergence normally
seen at high UTD; pixel tasks use lower UTD ~10 given compute cost). Enabled specifically
*because* LayerNorm bounds critic overestimation — without LN, cranking UTD up on this
recipe diverges. This UTD is applied inside a single `agent.update(batch, utd_ratio)` call
that internally does `utd_ratio` gradient steps per environment step collected.

## 3. Other confirmed hyperparameters (paper text + `configs/*.py`)
- Actor LR = Critic LR = Temp LR = 3e-4 (`sac_config.py`, `td_config.py`)
- Discount γ = 0.99
- Hidden dims = (256, 256) MLP for state-based
- Target network EMA τ = 0.005 (`td_config.py: config.tau = 0.005`)
- Init temperature α = 1.0 (state-based `sac_config.py`); 0.1 for pixel `drq_config.py`
- `backup_entropy = True` by default for SAC (state), but **False** for RLPD-pixels config
  (`rlpd_pixels_config.py`) — i.e. entropy is NOT bootstrapped into the target for the
  pixel/DrQ variant.
- Batch size: `train_finetuning.py:41` default total `batch_size=256` (split 128/128 at
  offline_ratio=0.5) — matches paper Table values (128 online + 128 offline = 256 total).
- Pixel encoder: CNN features (32,64,128,256), filters 3x3, stride 2, VALID padding,
  latent_dim=50, `encoder="d4pg"` (`configs/pixel_config.py`). Random-shift/crop
  augmentation is applied for the DrQ-style pixel variant (standard DrQ practice, shared
  conv encoder between actor and critic).
- `pretrain_steps` flag (default 0) exists: if >0, runs pure **offline** SAC updates (same
  actor-critic update, on offline-only batches) before online interaction starts — this is
  offline-RL *warm-up*, NOT BC pretraining. It's optional and off by default in the released
  configs.

## 4. Nuance on "BC data" — do not confuse with a BC loss
The `BinaryDataset` used for the sparse Adroit tasks has a flag
`include_bc_data=True` (`train_finetuning.py:55`, `binary_datasets.py:65,83-88`) that loads
an *additional offline transitions file* named `{env}_bc_sparse4.npy` — this is a dataset of
**rollout transitions collected by previously running a BC-trained policy**, added as more
rows in the offline replay buffer. It is **not** a BC loss and does not create/keep a BC
network at train time. This is the closest thing to "using a policy" in the whole recipe, and
even that is just "more (s,a,r,s') transitions," fed identically to expert demos.

## 5. Direct answer to the load-bearing question: is there a separate frozen base policy?

**No.** RLPD has exactly one learned policy: the SAC actor (stochastic Gaussian policy
network), trained end-to-end online from scratch (random init, no pretraining by default)
via the standard SAC policy-gradient loss on batches that happen to be 50% offline
transitions. There is no BC pretraining phase, no frozen policy checkpoint, no distillation.
The "prior data helps" purely through (1) providing off-policy-relevant Q-learning targets
early (so the critic has *something* informative before the policy has explored) and
(2) implicitly biasing the actor's early behavior via those Q-values, since better-Q actions
near the demo trajectories get reinforced by the standard actor loss. The offline data is
pure replay-buffer content, treated identically in the loss to online experience except for
being drawn from a separate buffer at a fixed ratio.

## 6. Implications for the UR7e + GELLO real-world HIL-SERL system

**What this means for "the banana base policy":**
- HIL-SERL (Luo et al. 2024) builds on top of RLPD, but HIL-SERL's setup typically *does*
  reference a pretrained/BC-style policy as part of its pipeline in some configurations —
  that is a HIL-SERL-layer addition, NOT something RLPD provides. RLPD itself gives you
  no mechanism to "load a frozen base policy and just fine-tune around it" — the actor is
  trained from scratch inside the RLPD loop. **This is a critical design decision we must
  make explicitly**: either (A) warm-start the RLPD actor's weights from a BC-pretrained
  checkpoint on the banana dataset (initialize params, then continue with pure SAC
  updates — RLPD's `pretrain_steps` offline-warmup is the closest analogous knob, but that
  warms up via off-policy critic/actor loss, not BC loss, so a true BC warm-start requires
  custom code outside RLPD's stock recipe), or (B) run a separate frozen base/scripted
  policy purely as the "autonomous" arm-mover during non-intervention timesteps while a
  distinct RLPD (SAC) actor is trained only on the accumulating buffer and only takes over
  execution once/if it's deemed reliable (this is closer to what real HIL-SERL deployments
  do — base policy is not identical to the RL policy being trained). **We must decide which
  of these two shapes our banana base policy takes; RLPD's paper doesn't answer this — it's
  a HIL-SERL-layer / our-own-design decision.**
- Reusable as-is: symmetric 50/50 sampling logic, critic LayerNorm-after-each-hidden-layer,
  10-ensemble + random-subset-min target, and pretraining-free actor training are all
  simple, environment-agnostic mechanics that transfer directly to any off-policy
  actor-critic loop (including SERL's SAC implementation, which HIL-SERL is built on) —
  cheap to port regardless of joint-space vs EEF-space action representation.
- Must be re-designed: (i) UTD=20 assumes fast, parallelizable simulated env steps; on a
  real UR7e each env step costs real wall-clock time (robot control loop + camera frame),
  so 20 gradient steps per env step is a *compute* budget question, not a data question —
  need to check if UTD=20 is even achievable within the real-time control loop without
  stalling policy inference, or whether async/decoupled training (as SERL/HIL-SERL do,
  running an actor-learner split across processes) is required. (ii) The offline buffer in
  RLPD is a static, fixed demo dataset sampled from throughout training; our setting adds
  a *third* data stream — live human GELLO interventions arriving continuously — which
  doesn't cleanly map to "offline_ratio fixed at 0.5 between exactly two buffers." Need a
  3-way (or dynamically-growing 2-way, intervention-data-appended-to-online-buffer) buffer
  design decision.
- Risky/unknown: (i) LayerNorm's OOD-bounding benefit was validated on sim benchmarks with
  clean state/pixel obs; real UR7e camera noise, lighting variance, and joint-space action
  scale differences vs. sim benchmarks (D4RL/Adroit/DMC) are untested territory — no
  guarantee critic LN alone prevents divergence on messy real demos. (ii) `backup_entropy`
  differs by domain (True for state SAC, False for pixel DrQ) — must decide from real-robot
  reward sparsity/action-noise characteristics, not blindly copy. (iii) The `num_min_qs`
  choice (1 vs 2) materially changes exploitation vs. pessimism; sparse Adroit binary-reward
  tasks (closest analog to a binary banana-task reward) used `num_min_qs=2`, suggesting
  that's the safer starting point for our sparse "did the right banana go in the pot" reward.

## 7. Sources
- arXiv:2302.02948 abstract page and ar5iv HTML rendering (paper text/ablations, one section
  possibly imprecise due to model-summarized extraction — code-verified facts above take
  precedence over any paper-text-only claims)
- `github.com/ikostrikov/rlpd`, official code release, cloned and inspected directly:
  `configs/{td,sac,drq,pixel,rlpd,rlpd_pixels}_config.py`, `train_finetuning.py`,
  `rlpd/agents/sac/sac_learner.py`, `rlpd/networks/{mlp,ensemble,pixel_multiplexer}.py`,
  `rlpd/data/binary_datasets.py`
