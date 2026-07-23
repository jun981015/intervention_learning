# configs/

`train_banana_ur7e.json` — the full hilrl-schema training config, authored in **M1**
(DESIGN §4.7 checklist). FULL knob port from `artifacts/hilserl/config/train_hilserl_ur7e.json`,
mapped onto the hilrl `TrainConfig` schema (`hilrl.core.config`) and updated for the **7D**
action space. Values that DIFFER from the rescued prep config (deliberately) and why:

| knob | prep (4D) | this config (7D) | reason |
|---|---|---|---|
| `output_features.action.shape` | `[3]` | `[6]` | 7D continuous dims = pos(3)+axis-angle rot(3); gripper is the discrete tail (`num_discrete_actions=3`, `DISCRETE_DIMENSION_INDEX=-1`). Stored action dim = 7. |
| `algorithm.discount` | `0.99` | **`0.997`** | ~333-step (~11 s @30 Hz) horizon vs 3.3 s; USER DECISION #3. Watch Q-divergence @M7. |
| `algorithm.use_backup_entropy` | `true` | **`false`** | RLPD-on-pixels + preserves BC warm-start (DESIGN §4.7; do NOT silently inherit dataclass default True). |
| `algorithm.target_entropy` | `null` (→ −3.5) | **`-21.0`** | explicit −3·total_action_dim (6 cont + 1 disc); strongly exploitation-biased so α-autotune can't erode the BC init (DESIGN §2.3). |
| `algorithm.num_subsample_critics` | `null` | `2` | sparse-reward guidance (R02 §6). |
| `buffer.offline_buffer_capacity` | `25000` | **`60000`** | prep 25k evicts as interventions grow; hilrl default 10k truncates ~54% of the 21524 demos (data-loss bug). |
| `buffer.online_buffer_capacity` | `100000` | `100000` | ~54k steps / 30-min session @30 Hz + headroom. |

Kept verbatim from prep: `num_critics=2`, `utd_ratio=2`, `online_ratio=0.5`,
`temperature_init=0.01`, `fps=30`, `control_time_s=20`, `end_effector_step_sizes=0.05`.

**realhil-only extensions** live under the `_realhil` block (hilrl's loader drops `_`-keys;
`realhil.config.load_config` parses them): `step_size=0.05`, **`rot_step_size=0.12`** (M1
choice, CONTRACTS §1), `v_max_policy=0.08`, plus `RobotCfg/GatewayCfg/CameraCfg/ArbiterCfg`.
Two M2 placeholders declared but NOT acted on in M1: `critic_pretrain_steps` (offline critic
warm-up) and `bc_warmstart_path` (learner-side BC init).
