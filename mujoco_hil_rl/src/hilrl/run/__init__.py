"""Runnable entry points for distributed HIL-RL training.

Two processes, wired by the gRPC transport layer:

  - ``python -m hilrl.run.learner --config <cfg.json>`` — GPU-side trainer. Builds
    the SAC algorithm + online/offline replay buffers + mixer + trainer, runs the
    LearnerService gRPC server, ingests actor transitions (routing interventions
    into the offline buffer), trains, pushes weights, and checkpoints.
  - ``python -m hilrl.run.actor --config <cfg.json>`` — robot/actor-side rollout.
    Builds the policy, connects to the learner, runs the env rollout on the MAIN
    thread (viewer / pynput constraint), and streams transitions + episode stats
    back over three background gRPC threads.

Three-node deployment (user requirement): learner, actor/robot, and (future)
human-controller node are independently addressable. ALL endpoints come from
``cfg.actor_learner.{learner_host, learner_port}`` — no hardcoded localhost in
library code (the config default ``127.0.0.1`` is single-machine convenience).
The teleop ``InputDevice`` protocol already supports a future network-proxy
device, so the human controller can live on its own node.
"""
