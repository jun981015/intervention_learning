# hil-rl

**Standalone HIL-SERL / RLPD 연구 스택** — LeRobot의 `rl/` 서브시스템에서 핵심만 추출해 lerobot 의존성 없이 재구성한 리포.

MuJoCo(gym_hil) 시뮬레이션에서 **SAC + RLPD**(offline demo 50:50 혼합)로 정책을 온라인 학습하면서, 사람이 **실시간으로 개입(intervention)** 해서 행동을 교정할 수 있다. 개입 transition은 자동으로 demo(offline) buffer에 추가되어 학습 타깃이 된다 — 이것이 HIL-SERL의 핵심 메커니즘이다.

> 참고 논문: HIL-SERL (Luo et al. 2024, arXiv:2410.21845) · RLPD (Ball et al. 2023, arXiv:2302.02948)

---

## 1. 설치

요구사항: Linux, Python ≥ 3.10 (3.12 권장), [uv](https://docs.astral.sh/uv/), NVIDIA GPU(권장).
시스템 라이브러리: headless 렌더링 시 `libegl1` (`sudo apt install libegl1`), viewer 사용 시 디스플레이 필요.

```bash
cd ~/hil-rl
uv sync          # .venv 생성 + 전체 의존성 설치 (torch CUDA 포함, ~5GB)
```

설치 확인:

```bash
uv run pytest tests -q -m "not egl and not slow"        # 빠른 테스트 (~3초)
MUJOCO_GL=egl uv run pytest tests -q -m "egl or slow"   # 렌더링 포함 테스트
```

전부 통과하면 세팅 끝.

---

## 2. 빠른 시작

### 2-1. 사람 없이 돌려보기 (scripted 개입, headless)

키보드 없이 전체 파이프라인이 도는지 확인하는 모드. `configs/smoke_test.json`은 `ScriptedInputDevice`가 정해진 스케줄로 가짜 개입을 넣는다.

```bash
# 터미널 1 — learner (GPU)
uv run python -m hilrl.run.learner --config configs/smoke_test.json --demos data/demos.pt

# 터미널 2 — actor (headless 렌더링)
MUJOCO_GL=egl uv run python -m hilrl.run.actor --config configs/smoke_test.json
```

learner 로그에서 `online buffer` 성장, `loss_critic` 감소, weight push가 보이고, actor 로그에서 `Loaded new parameters from Learner`가 보이면 정상.

### 2-2. 실제 HIL 학습 세션 (키보드 개입)

```bash
# 터미널 1 — learner 먼저 (demo seed 포함; --demos 생략 시 demo 없이 개입만으로 시작)
uv run python -m hilrl.run.learner --config configs/gym_hil_sac.json --demos data/demos.pt

# 터미널 2 — actor + MuJoCo viewer (learner가 뜬 다음 실행, 디스플레이 필요)
uv run python -m hilrl.run.actor --config configs/gym_hil_sac.json --viewer
```

viewer 창에서 정책이 큐브 집기를 시도하는 게 보인다. 망치고 있으면 **Space로 개입**해서 직접 조종 → 다시 Space로 정책에게 반환. 개입 중에는 viewer에 "HUMAN CONTROL" HUD가 뜬다.

#### 키보드 조작 (gym_hil KeyboardController 기준)

| 키 | 동작 |
|---|---|
| **Space** | 개입 ON/OFF 토글 (핵심!) |
| ↑ / ↓ | EE +x / −x |
| ← / → | EE +y / −y |
| Shift_R / Shift(L) | EE +z / −z |
| Ctrl_R / Ctrl_L | gripper 열기 / 닫기 |
| Enter | 에피소드 성공 처리 (reward 1.0 + 종료) |
| Esc | 에피소드 실패 처리 (종료) |
| R | 에피소드 폐기 (rerecord — buffer에 안 들어감) |

게임패드는 config의 `env.control_mode`를 `"gamepad"`로 (RB 홀드 = 개입).

### 2-3. CLI 옵션

| 명령 | 옵션 | 설명 |
|---|---|---|
| `hilrl.run.learner` | `--config` (필수) | 학습 config JSON |
| | `--demos` (기본 `data/demos.pt`) | offline demo 파일. 없으면 demo 없이 시작 |
| | `--output-dir` | checkpoint/로그 위치 (기본 `outputs/<job_name>`) |
| `hilrl.run.actor` | `--config` (필수) | learner와 같은 config 사용 |
| | `--viewer` | MuJoCo passive viewer 열기 |

**실행 순서는 항상 learner → actor.** actor는 learner의 `Ready` RPC에 연결될 때까지 재시도하다가 60초 후 포기한다.

---

## 3. 코드 구조

```
src/hilrl/
├── core/           # 모든 모듈의 공통 기반 (다른 hilrl 모듈에 의존하지 않음)
│   ├── constants.py    # obs/action key 문자열 ("observation.state" 등 — lerobot 호환 이름)
│   ├── types.py        # Transition / BatchTransition / TeleopEvents / TrainingStats
│   ├── interfaces.py   # InputDevice·Agent Protocol + env obs/info 계약 문서
│   ├── normalize.py    # Normalizer (MEAN_STD/MIN_MAX; action은 연속 3차원만, gripper 통과)
│   └── config.py       # plain dataclass config 트리 + JSON 로더 (draccus 없음)
├── rlpd/           # ① 학습 모듈 (swappable)
│   ├── networks.py     # GaussianActorNetwork: encoder(resnet10/default)+actor+critic+DiscreteCritic
│   ├── sac.py          # SACAlgorithm: UTD 루프, temperature 자동 튜닝, target EMA, feature 캐싱
│   ├── buffer.py       # ReplayBuffer: uint8 이미지 저장(4× 절약), DRQ aug, save_pt/from_pt
│   ├── mixer.py        # OnlineOfflineMixer: online:offline 혼합 (빈 offline → online-only 폴백)
│   ├── trainer.py      # RLTrainer: 배치 샘플→정규화→algorithm.update 1 step
│   └── checkpoint.py   # safetensors 분할 저장 (atomic, temp→rename)
├── sim/            # ② 시뮬레이션 모듈 (swappable)
│   ├── gym_hil_env.py  # make_env(): gym_hil 조각들을 수동 조립 (아래 wrapper 순서 참고)
│   └── obs.py          # raw obs dict → torch 배치 (CHW float [0,1]; 정규화는 안 함)
├── teleop/         # ③ 수동 제어 모듈 (swappable) — 표준 4D action만 출력
│   ├── keyboard.py     # KeyboardInputDevice (gym_hil 컨트롤러 재사용 + 'R'키 버그 픽스)
│   ├── gamepad.py      # GamepadInputDevice (pygame; macOS HID 폴백)
│   └── scripted.py     # ScriptedInputDevice — 테스트/headless용 가짜 개입
├── intervention/   # 연구 핵심 모듈
│   ├── gate.py         # InterventionWrapper: 개입 시 action 교체 + 이벤트 처리
│   └── routing.py      # action_to_store() / is_intervention_step() — buffer 라우팅 규칙
├── transport/      # gRPC actor↔learner (lerobot transport 포팅; 2MB 청킹 스트림)
└── run/            # 배선(wiring) 레이어 — 모듈 조립은 여기서만
    ├── actor.py        # rollout 프로세스 (env는 메인 스레드, 통신은 백그라운드 3스레드)
    └── learner.py      # 학습 프로세스 (수신 스레드 + 학습 루프 + checkpoint/pruning)
```

기타: `configs/` 학습 설정 JSON · `data/` demos.pt · `scripts/convert_demos.py` (lerobot→demos.pt 변환; **유일하게 lerobot을 import하는 파일**, lerobot venv에서 실행) · `tests/` pytest 스위트 · `CONTRACTS.md` 모듈 간 데이터 계약 원문.

### 의존성 규칙 (모듈 교체가 쉬운 이유)

```
core ←─ rlpd, sim, teleop, intervention, transport   (전부 core만 의존)
sim ←─ intervention.gate                             (env factory가 gate를 적용)
run ←─ 전부                                          (조립은 run에서만)
```

`rlpd`는 `sim`/`teleop`을 모르고, `teleop`은 env를 모른다. 순환 없음.

### 한 step의 데이터 흐름

```
[ACTOR 프로세스]                                  [LEARNER 프로세스]
raw obs ─ sim.obs.obs_to_batch ─→ torch 배치
        ─ Normalizer.normalize_obs ─→ 정규화 obs
        ─ policy.select_action ─→ raw action (4,)
        ─ Normalizer.unnormalize_action (연속 3차원만)
        ─ env.step(action)
             └─ InterventionWrapper: 개입 중이면 action을 사람 것으로 교체,
                info["is_intervention"], info["teleop_action"]=실행된 action 기록
        ─ routing.action_to_store(info) ─→ buffer에 저장할 action 결정
        ─ episode 단위로 gRPC 전송 ─────────────→ online buffer에 add
                                                  개입 transition이면 offline buffer에도 add ★
        ←──────── weight push (episode 경계) ──── OnlineOfflineMixer 50:50 샘플
                                                  → Normalizer → SAC update (UTD)
```

★ 가 HIL-SERL의 핵심: 사람의 교정이 곧바로 demo 데이터가 된다.

### Wrapper 스택 순서 (변경 금지 — 순서가 틀리면 조용히 깨짐)

```
PandaPickCubeGymEnv               # gym_hil 베이스 (MuJoCo + opspace IK)
 └ GripperPenaltyWrapper          # gripper 전환 페널티 (EEAction의 7D 출력을 봐야 함)
   └ EEActionWrapper              # 4D [dx,dy,dz,gripper] → 7D 변환
     └ InterventionWrapper        # ★ 우리 gate (4D agent 공간에서 동작)
       └ PassiveViewerWrapper     # (옵션) viewer — gate의 info를 읽어 HUD 표시
         └ TimeLimit              # control_time_s × fps 스텝 제한
```

---

## 4. Config 가이드 (`configs/gym_hil_sac.json`)

| 블록 | 주요 필드 | 설명 |
|---|---|---|
| (루트) | `fps` 10 / `control_time_s` 30 | 제어 주기와 에피소드 길이 (30초 = 300 step) |
| | `batch_size` 256 / `steps` 100000 | 배치 크기 / **learner 종료 스텝** |
| | `save_freq` 2000 / `keep_last_checkpoints` 3 | 저장 주기 / **최근 N개만 유지** (buffer 포함이라 회당 수백 MB — 0이면 무제한, 디스크 주의) |
| `env` | `task`, `control_mode` | gym_hil 태스크 / `keyboard`·`gamepad`·`scripted`·`none` |
| `policy` | `vision_encoder_name` "lerobot/resnet10" | frozen 비전 인코더 (첫 실행 시 HF에서 다운로드). `null`이면 경량 CNN |
| | `latent_dim` 64 / `shared_encoder` true | encoder 출력 차원 / actor·critic 공유 |
| | `num_discrete_actions` 3 | gripper 이산 action 수 (DiscreteCritic 담당) |
| `algorithm` | `utd_ratio` 2 / `num_critics` 2 | **RLPD 연구 노브**. 원논문 권장은 UTD 20 / ensemble 10 — 올리면 계산량 비례 증가 |
| | `discount` 0.97 / `temperature_init` 0.01 | SAC 표준 하이퍼파라미터 |
| `buffer` | `online_ratio` 0.5 | online:offline 혼합비 (0.5 = RLPD symmetric sampling) |
| | `online_step_before_learning` 100 | 학습 시작 전 최소 online transition 수 |
| `actor_learner` | `learner_host/port` | gRPC 주소 — **분산 배치는 이것만 바꾸면 됨** (§7) |
| `dataset_stats` | per-key mean/std·min/max | Normalizer 통계. obs key를 바꾸면 여기도 맞춰야 함 |

잘못된 key를 쓰면 로드 시 **unknown-key 경고**가 뜬다 (`scripted_*`, `_*` 프리픽스는 예외 — scripted device 설정용).

---

## 5. Demo 데이터 (`data/demos.pt`)

RLPD의 offline buffer 시드. 기본 포함된 파일은 `lilkm/pick_cube_franka_panda_30`(30 episode / 458 transition)을 변환한 것.

스키마 (format_version 1):

```python
{"format_version": 1,
 "states":      {key: Tensor(N, ...)},   # 이미지는 uint8 (N,3,128,128) [0,255], state는 float32
 "actions":     Tensor(N, 4) float32,    # [dx, dy, dz, gripper{0,1,2}]
 "rewards":     Tensor(N,)  float32,
 "dones":       Tensor(N,)  bool,
 "truncateds":  Tensor(N,)  bool,
 "next_states": {key: Tensor(N, ...)},
 "complementary_info": {"discrete_penalty": Tensor(N,) f32, "is_intervention": Tensor(N,) bool}}
```

새 demo 변환 (lerobot 환경에서 1회 실행):

```bash
cd ~/lerobot
uv run --no-sync python ~/hil-rl/scripts/convert_demos.py \
    --repo-id <hf-dataset-id> --out ~/hil-rl/data/demos.pt
```

demos.pt의 obs key가 `cfg.policy.input_features`와 다르면 learner가 시작 시점에 양쪽 key 목록을 보여주며 즉시 실패한다 (런타임 중 cryptic 에러 방지).

---

## 6. Checkpoint

`outputs/<job_name>/checkpoints/<step:08d>/`에 저장:

```
00002000/
├── pretrained_model/model.safetensors   # policy (actor + encoder + discrete critic)
├── algorithm/model.safetensors          # critic ensemble + targets + log_alpha
├── optimizer/<name>.safetensors+meta    # 4개 optimizer 상태
├── training_state/training_step.json    # {"step", "interaction_step"}
└── buffer/{online,offline}.pt           # replay buffer 전체 (demos.pt와 같은 스키마)
```

- 저장은 atomic (temp → rename), `last` 심볼릭 링크가 최신을 가리킴
- **`keep_last_checkpoints`(기본 3)개를 넘는 오래된 checkpoint는 자동 삭제** — buffer 포함이라 무제한 보관 시 디스크가 순식간에 참
- learner는 Ctrl-C 등 어떤 종료 경로에서도 마지막 상태를 한 번 저장하고 끝남
- ⚠️ **resume은 아직 CLI에 배선 안 됨**: `rlpd.checkpoint.load_checkpoint`/`load_buffer`는 구현돼 있으니 필요하면 `run/learner.py`에서 학습 시작 전에 호출하도록 몇 줄 추가하면 된다

---

## 7. 분산 배치 (3-노드 시나리오)

모든 엔드포인트가 config에서 나오므로 코드 수정 없이 분리 가능:

```jsonc
// learner가 GPU 서버, actor가 로봇 PC인 경우
"actor_learner": {
  "learner_host": "0.0.0.0",      // learner 쪽: 모든 인터페이스에서 수신
  "learner_port": 50051
}
// actor 쪽 config에서는 learner_host를 GPU 서버 IP로
```

제어기(teleop)를 또 다른 노드로 분리하려면: `InputDevice` Protocol(connect/get_action/get_events/disconnect)을 만족하는 네트워크 프록시 클래스를 `teleop/`에 추가하고 `run/actor.py`의 `make_input_device`에 분기 하나 추가 — gate·env·학습 코드는 손댈 필요 없음.

---

## 8. 확장 가이드 (연구 포인트)

| 하고 싶은 것 | 어디를 만지나 |
|---|---|
| **개입 방식 변형** (blending, shared autonomy, gating policy) | `intervention/gate.py`의 `_resolve_action(policy_action, device_action, intervening)` 오버라이드 — 이 메서드가 "최종 실행 action 결정"을 캡슐화함 |
| **알고리즘 교체** | `rlpd/`에 새 클래스 (Agent Protocol: select_action/update/get_weights/load_weights 충족) + `run/learner.py`의 `build_policy_and_algorithm()` 수정 (~5줄) |
| **다른 MuJoCo env / 태스크** | `sim/`에 새 factory. obs `{"agent_pos", "pixels":{...}}` + info `{"is_intervention", "teleop_action", "succeed", "discrete_penalty"}` 계약 유지 (`core/interfaces.py` 문서 참고). ⚠️ **InterventionWrapper 적용을 factory 안에서 직접 해야 함** (gym_hil_env.py 참고) |
| **새 입력 장치** (스페이스마우스, VR, leader arm…) | `teleop/`에 InputDevice 구현 (출력은 numpy (4,) + 이벤트 dict뿐 — torch/env 의존 금지) + `make_input_device`에 분기 추가 |
| **RLPD 원논문 세팅 실험** | config에서 `utd_ratio: 20`, `num_critics: 10`, `num_subsample_critics: 2` |
| **obs key 변경** | 비추천 — `core/constants.py`의 lerobot 이름이 buffer의 DRQ 감지(`startswith("observation.image")`)·config·demo 파일에 걸쳐 있음 |

---

## 9. 테스트

```bash
uv run pytest tests -q -m "not egl and not slow"        # 단위/계약 테스트 (~3초, 렌더링 불필요)
MUJOCO_GL=egl uv run pytest tests -q -m "egl or slow"   # env 조립 + scripted 개입 E2E + 미니 학습 루프
```

`egl` 마커 = MuJoCo 렌더링 필요. `slow` = 실제 env 루프 포함. CI에서는 fast만 돌려도 계약 위반은 잡힌다.

---

## 10. 알려진 제약 / 트러블슈팅

- **`MUJOCO_GL=egl`**: headless 실행 시 필수. viewer(`--viewer`)는 디스플레이(GLFW) 필요
- **resnet10 첫 로드**: HF Hub에서 다운로드 (`trust_remote_code=True`) — 오프라인 환경이면 `vision_encoder_name: null`로
- **learner가 죽으면 actor도 종료됨** (gRPC 스레드가 shutdown을 전파) — actor만 다시 띄우지 말고 learner부터 순서대로 재시작
- **port 50051 사용 중**: learner가 bind 실패 시 즉시 에러로 죽음. `ss -tlnp | grep 50051`로 잔존 프로세스 확인
- 일부 config 노브는 아직 미배선 (대표: `policy.use_amp`, `env.reset.*`, `buffer.mixer`) — 값을 바꿔도 효과 없음
- 사람이 Esc/Enter로 에피소드를 끝내면 `terminated=True`(bootstrap 차단)로 처리됨 — gym_hil/lerobot과 동일한 의미론이지만 truncation 연구 시 유의 (`intervention/gate.py` 참고)
- demo 없이(`--demos` 생략) 시작하면 첫 개입이 들어올 때까지 mixer가 자동으로 online-only 샘플링

---

## 출처

LeRobot(Apache-2.0)의 `rl/` 서브시스템에서 추출·재구성. 알고리즘 수학(SAC loss, UTD, target EMA)은 lerobot 구현과 의미론적으로 동일하게 유지했고, draccus/HubMixin/LeRobotDataset/processor 프레임워크를 plain Python으로 대체했다. 모듈별 출처는 각 파일 docstring에 명시. 모듈 간 동결된 데이터 계약 원문은 [`CONTRACTS.md`](./CONTRACTS.md) 참고.
