# real_hil_rl/ — 확정 결정사항 (build 기준선)

> 이 파일이 `DESIGN.md`(Fable5 기획)의 추천보다 **우선**한다. 구현 에이전트는 여기에 맞춰 짓는다.
> 작성: 2026-07-24, 사용자(Theo) 승인 반영.

## 사용자 확정 결정

| # | 항목 | 확정 | DESIGN.md 추천 대비 |
|---|---|---|---|
| 1 | Base policy 통합 | **B+** — banana 데모로 SAC `GaussianActorNetwork` BC 웜스타트 → RLPD 온라인. learner-side init + 필수 critic pretrain + tamed target_entropy. | 추천과 동일 |
| 2 | RL action space | **7D now** = `[dx,dy,dz, wx,wy,wz, g]` (per-tick TCP delta + axis-angle 회전 delta + discrete gripper). **오프라인 버퍼를 회전 delta로 재빌드해야 함**(M1 범위). network 연속차원 3→6, config/wire schema 갱신. | ⚠️ 추천(4D v0)을 **넘어선 선택**. DESIGN §3.7의 "v1 업그레이드 경로"를 v0 범위로 승격. |
| 3 | 개발 착수 | **M0–M5 지금 착수** (로봇 없이 되는 단계). Opus fleet, 작성자≠검수자. | 추천과 동일 |
| 4 | HF 백업 | **완료(정정됨)** — 아래 "HF 실측" 참조. | 부분 정정 |

## 기타 knob — DESIGN.md 추천 기본값으로 진행 (사용자 명시적 반대 없으면)
- 할인 `γ=0.997` (M1 gate에서 Q-divergence 관찰, 필요시 episode 단축 fallback)
- UI: **PyQt5** (gello GUI family 확장)
- Takeover 트리거: **UI 버튼** v0 (foot pedal/hotkey는 나중에 쉽게 추가)
- Gripper 채널: gateway launch remap으로 **gate** (dual-writer 제거)
- 속도 천장: `v_max`와 `v_max_policy` 통일, M6에서 ~0.3 m/s로 함께 램프
- `step_size=0.05` 유지 (executed-action 저장으로 데이터 일관성 보장; 필요시 renorm이 escape hatch)
- 제어 모드: RL은 **EEF-delta only** (joint-delta 컨트롤러는 v0 미구현)
- git: `add-real-hil-rl` 브랜치에서 작업 (현재 HEAD가 mujoco_hil_rl 포함). commit은 사용자 요청 시.

## 사용자 추가 가이드 (2026-07-24)
- **lerobot 기반 코드를 과하게 보존할 필요 없음.** 새 하드웨어+데이터셋에 맞춰 HIL-SERL로 재편성이 목적. lerobot은 dataset 변환/classifier 로딩용 pip dep로만 사용(기획과 일치).
- **base policy 재학습 허용** — B+ BC 웜스타트 + 7D 버퍼 재빌드로 자연히 재학습됨.
- 원본 `rail-berkeley/hil-serl`는 로컬 `/home/theo_lab/hil-serl`에 이미 있고 조사 완료(R04). 필요시 temp에 fresh clone 가능.

## HF 실측 (정정 — DESIGN §0A의 "미publish" 주장은 이 번들엔 틀림)
- ✅ `Bigenlight/banana_in_pot_hilserl` (model): **이미 12파일 전부 HF에 존재** (README, config `train_hilserl_ur7e.json`, `reward_classifier/checkpoint/model.safetensors`, `ur7e.urdf`, `joint_to_ee.py`, assets). 재푸시 불필요.
- ✅ `Bigenlight/banana_in_pot_lerobot_v3`, `banana_in_pot_ee_lerobot_v3`, `banana_in_pot_raw`: HF에 존재 (7D 재빌드 소스).
- ✅ `Bigenlight/banana_in_pot_rl` (dataset, **private**): 4D EE-delta offline RL buffer 54M — 백업 완료(2026-07-24). 직전까지 휴지통에만 존재했던 유일한 미백업 자산.
- 로컬 구조본: `real_hil_rl/artifacts/` (payload git-ignored, `manifest.sha256` 커밋).

## 7D 결정의 구현 파급 (구현 에이전트 필독)
1. **오프라인 버퍼 재빌드**: `banana_in_pot_ee_lerobot_v3`(또는 raw + `convert_to_lerobot_ee_action.py`의 6D-rot 유틸)에서 per-tick **회전 delta**(axis-angle)를 뽑아 `[dx,dy,dz,wx,wy,wz,g]`로. FK는 `artifacts/hilserl/joint_to_ee.py` 재사용.
2. **executed-action 저장**: gateway가 매 tick FK로 실측 delta 계산 시 **회전 delta도 포함**(연속 obs pair의 TCP pose 회전 차이 → axis-angle).
3. **network/config**: SAC actor 연속 head 3→6, critic action dim 4→7, tanh 범위/스케일(회전 delta 정규화 상수) 정의 필요.
4. **EEF 클러치**: gello `EefDeltaController`는 이미 회전을 unit-gain으로 적용(§3.7) → 7D가 오히려 클러치 능력과 정합. 개입 시 회전이 손실 없이 기록됨.
5. **wire schema**: `action: float32[7]`, `executed_action: float32[7]`.
