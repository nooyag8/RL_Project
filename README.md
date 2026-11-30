# RL_Project
# Domain Randomization이 물리적 환경 변화에 대한 강화학습 기반 로봇 제어의 강건성에 미치는 영향

**The Effect of Domain Randomization on the Robustness of Reinforcement Learning-Based Robotic Control under Physical Parameter Variations**

## 1. 프로젝트 소개

본 프로젝트는 MuJoCo 물리 시뮬레이션 환경에서 강화학습 기반 로봇 팔 제어 모델을 구현하고, Domain Randomization 적용 여부에 따른 로봇 제어의 강건성과 일반화 성능을 비교·분석하는 것을 목표로 한다.

일반적인 강화학습 모델은 특정한 물리적 환경에서 학습하기 때문에, 학습 당시와 다른 물리적 조건이 주어지면 제어 성능이 저하될 수 있다.

이를 해결하기 위한 방법 중 하나인 \*\*Domain Randomization(DR)\*\*은 학습 과정에서 환경의 물리적 파라미터를 무작위로 변경하여 다양한 조건을 경험하도록 하는 기법이다.

본 프로젝트에서는 로봇 팔의 \*\*질량(Mass)\*\*과 \*\*관절 감쇠 계수(Joint Damping)\*\*를 주요 변경 변수로 설정한다. 이를 통해 각 물리적 요소의 개별적인 영향과 복합적인 변화가 로봇 제어 성능에 미치는 영향을 분석한다.

또한 학습 과정에서 경험하지 못한 물리적 조건에서도 안정적으로 목표에 도달할 수 있는지 평가하여 Domain Randomization의 일반화 효과를 확인한다.

## 2. 연구 목표 및 질문

### 연구 목표

- MuJoCo 기반 2관절 로봇 팔 제어 환경 구현
- PPO(Proximal Policy Optimization)를 활용한 로봇 제어 모델 학습
- 질량 및 관절 감쇠 계수의 무작위화에 따른 성능 변화 분석
- 학습 범위 내·외의 물리적 환경에서 강건성 및 일반화 성능 평가

### Research Questions

- **RQ1.** Domain Randomization을 적용한 모델은 고정된 환경에서 학습한 모델보다 물리적 환경 변화에 강건한가?
- **RQ2.** 질량과 관절 감쇠 중 어떤 물리적 파라미터를 무작위화하는 것이 제어 성능 향상에 더 효과적인가?
- **RQ3.** 질량과 관절 감쇠를 동시에 무작위화하면 개별적으로 무작위화했을 때보다 더 높은 강건성을 보이는가?
- **RQ4.** 학습 과정에서 경험하지 못한 물리적 조건에서도 성능을 유지할 수 있는가?

## 3. 연구 환경 및 기술 스택

| 구분                     | 내용                                           |
| ---------------------- | -------------------------------------------- |
| Physics Simulator      | MuJoCo 4.0.1                                 |
| Environment            | Gymnasium 1.4.0 MuJoCo Reacher-v5            |
| Reinforcement Learning | PPO                                          |
| Algorithm Library      | Stable-Baselines3 2.9.2 (PyTorch 2.15.0)     |
| Programming Language   | Python 3.12                                  |
| Main Variables         | Mass(유효 관성), Joint Damping                 |
| Task                   | Robotic Arm Reaching                         |
| Evaluation             | Success Rate, Episode Reward, Minimum Distance (보조: Final Distance) |

학습은 두 대의 macOS 컴퓨터(Apple Silicon, CPU)에서 위 버전으로 수행하였다. 학습률과 클리핑 계수가 상수이고 학습이 결정적이므로 같은 seed의 300k 모델은 500k 학습의 해당 시점 정책과 같다. 단, Mass DR의 300k 모델(`models/mass_dr/300k/`)은 다른 컴퓨터에서 별도로 학습되어 500k 학습과 독립된 실행이다.

### 로봇 제어 과제

2관절 로봇 팔의 끝부분(End-effector)이 주어진 목표 위치에 도달하도록 학습한다.

- **State:** 관절 위치, 관절 속도, 목표 위치 등 환경에서 제공하는 관측값
- **Action:** 두 관절에 적용하는 연속형 토크 제어
- **Reward:** Reacher-v5 기본 보상 $r_t = -\lVert p_{tip} - p_{target} \rVert_2 - \lVert a_t \rVert_2^2$ (거리 비용과 제어 비용의 가중치 모두 1)
- **Policy:** PPO 기반 제어 정책

## 4. 실험 설계

### 4.1 학습 환경 구성

총 4개의 실험군을 구성하여 Domain Randomization 적용 방식에 따른 성능을 비교한다.

| 실험군 | 질량(Mass)     | 관절 감쇠(Joint Damping) | 설명              |
| --- | ------------ | -------------------- | --------------- |
| A   | 1.0 고정       | 1.0 고정               | Baseline        |
| B   | 0.8\~1.2 무작위 | 1.0 고정               | 질량만 무작위화        |
| C   | 1.0 고정       | 0.5\~1.5 무작위         | 감쇠만 무작위화        |
| D   | 0.8\~1.2 무작위 | 0.5\~1.5 무작위         | 질량 및 감쇠 동시 무작위화 |

※ 파라미터는 기본 환경의 값을 1.0으로 정규화한 배율이다.

※ Domain Randomization 적용 시 각 에피소드 시작 시 파라미터를 샘플링하고, 에피소드가 진행되는 동안에는 해당 값을 유지한다.

※ **질량(Mass) 배율의 정의**: Reacher-v5의 관절에는 armature=1(모터 회전자 관성)이 있어, 링크 질량(0.036 kg)·링크 관성만 바꾸면 관절 관성이 ×1.3에서도 0.04%밖에 변하지 않아 동역학에 사실상 영향이 없다. 따라서 질량 배율은 **링크 질량·링크 관성·관절 armature를 같은 배율로 함께 스케일링**하는 "팔 전체의 유효 관성 배율"로 정의한다. 모든 모델은 `models/{실험}/{스텝}/seed_{seed}/`에 저장된다.

※ 초기 버전(v1)은 링크 질량·관성만 바꾸어 B·D가 각각 A·C와 사실상 같은 조건에서 학습되었다. 이 모델과 결과는 참고용으로 `models/{mass_dr,combined_dr}/{스텝}_v1/`, `results/{mass_dr,combined_dr}/{스텝}_v1/`, `results/evaluation_t1_t5_{스텝}_v1/`, `results/figures/training_curves_{스텝}_v1/`에 보관하며 논문에는 사용하지 않는다.

### 4.2 테스트 환경 구성

학습된 모델을 다양한 물리적 조건에서 평가한다.

| 테스트 환경 | 질량 배율 | 감쇠 배율 | 평가 목적           |
| ------ | ----: | ----: | --------------- |
| T1     |   1.0 |   1.0 | 기본 환경           |
| T2     |  1.15 |   1.0 | 질량 변화           |
| T3     |   1.0 |   1.4 | 감쇠 변화           |
| T4     |  1.15 |   1.4 | 복합 변화           |
| T5     |   1.3 |  1.75 | 학습 범위 밖 환경(OOD) |

- T1\~T4: 학습 범위 내 물리적 조건에서의 성능 평가
- T5: 학습 범위를 벗어난 물리적 조건에서의 일반화 성능 평가
- 모든 모델(A\~D)과 모든 테스트 환경(T1\~T5)은 같은 에피소드 시드(100000\~)로 평가하여, 같은 목표 위치 집합에 대한 짝지은 비교가 되도록 한다.

### 4.3 평가 지표

| 평가 지표                   | 설명                                 |
| ----------------------- | ---------------------------------- |
| Success Rate            | 에피소드 동안 최소 거리가 0.05 m 이하에 한 번이라도 도달한 에피소드의 비율 (도달 후 유지 여부는 반영하지 않음) |
| Episode Reward          | 에피소드별 누적 보상                        |
| Minimum Distance        | 에피소드 동안 End-effector와 목표 사이 평면 거리의 최솟값 |
| Final Distance (보조)    | 에피소드 종료 시점의 End-effector와 목표 사이 거리   |
| Performance Degradation | 기본 환경(T1) 대비 테스트 환경에서의 성능 저하율       |

성능 저하율은 seed별로 계산한 뒤 세 seed(42, 43, 44)에 대해 평균한다.

$$
D_i = \frac{1}{K}\sum_{k=1}^{K}\frac{S^{(k)}_{T1}-S^{(k)}_{T_i}}{S^{(k)}_{T1}}\times 100
$$

보상 저하율 $(R_{T1}-R_{T_i})/|R_{T1}|$과 최소 거리 증가율 $(d_{T_i}-d_{T1})/d_{T1}$도 같은 방식으로 계산하며, 세 지표 모두 양수가 성능 저하를 뜻한다. 기준 성공률이 낮은 seed에서는 작은 절대 변화도 큰 상대 저하율로 나타나므로 성공률 차이(%p)도 함께 확인한다. 표의 ± 값은 세 seed 간 표본표준편차이다.

### 4.4 실행 및 결과 재현

모든 명령은 저장소 루트에서 실행한다. 학습량은 `configs/ppo_config.py`의 `TOTAL_TIMESTEPS`(300k 또는 500k)로 정한다.

```bash
# 1) 학습 (seed 42, 43, 44 각각 실행)
python -m training.train_ppo --seed 42                            # A: Fixed -> models/fixed/{steps}/
python -m training.train_rand --experiment mass_dr --seed 42      # B -> models/mass_dr/{steps}/
python -m training.train_rand --experiment damping_dr --seed 42   # C -> models/damping_dr/{steps}/
python -m training.train_rand --experiment combined_dr --seed 42  # D -> models/combined_dr/{steps}/

# 2) T1~T5 평가
python -m evaluation.evaluate_all --episodes 100 --steps 500k     # -> results/evaluation_t1_t5_500k/

# 3) 표·그림
python -m evaluation.make_tables_t1_t5 --steps 500k
python -m evaluation.plot_t1_t5 --steps 500k
python -m evaluation.plot_training --steps 500k                    # -> results/figures/training_curves_500k/

# 4) 통계 검정과 짝지은 비교 (논문 IV-C의 z/Welch/McNemar 값과 짝지은 비교 표)
python -m evaluation.stats_tests                                   # -> results/stats/
```

논문의 수치는 `results/evaluation_t1_t5_{300k,500k}/`, `results/figures/training_curves_{300k,500k}/`, `results/stats/`의 결과를 사용한다. `_v1` 폴더와 `evaluation/evaluate_ppo_reach.py`의 결과(`results/evaluation_ppo_reach_*`)는 이전 모델 또는 다른 평가 seed를 사용한 결과이므로 논문 수치와 다르다.

## 5. 기대 효과

- 물리적 파라미터 변화가 강화학습 기반 로봇 제어에 미치는 영향 분석
- 질량 및 관절 감쇠의 개별·복합 무작위화 효과 비교
- Domain Randomization의 강건성 및 일반화 성능 평가
- 기본 환경에서의 제어 성능과 새로운 환경에서의 일반화 성능 사이의 Trade-off 분석


## 6. 팀 구성

| 역할 | 이름  | 
| --- | ---- |
| 팀장 | 박가윤 |
| 팀원 | 김태희 |
| 팀원 | 송예원 |