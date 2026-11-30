"""
Reacher-v5 물리 파라미터 Domain Randomization.

[Mass(관성) 변화의 정의]
Reacher XML의 관절에는 armature=1(모터 회전자 관성)이 설정되어 있고, 링크 질량(0.036 kg)과
링크 관성(~4e-5)은 그보다 수만 배 작습니다. 따라서 body_mass/body_inertia만 바꾸면
관절 관성 행렬이 거의 변하지 않아(×1.3에서도 0.04% 변화) 동역학에 영향을 주지 못합니다.

그래서 mass_scale은 "팔 전체의 유효 관성 배율"로 정의하고,
링크 질량·링크 관성·관절 armature를 같은 배율로 함께 스케일링합니다.
(damping_scale은 기존과 동일하게 관절 감쇠 dof_damping을 스케일링합니다.)
"""

from typing import Dict, List, Tuple

import gymnasium as gym
import mujoco
import numpy as np

BODY_NAMES: Tuple[str, ...] = ("body0", "body1")
JOINT_NAMES: Tuple[str, ...] = ("joint0", "joint1")


def _resolve_ids(model: mujoco.MjModel) -> Tuple[List[int], List[int]]:
    """Reacher 링크 body ID와 관절 DOF 주소를 반환합니다."""
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in BODY_NAMES]
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
    if any(i < 0 for i in body_ids):
        raise ValueError("Reacher body name not found.")
    if any(i < 0 for i in joint_ids):
        raise ValueError("Reacher joint name not found.")
    dof_ids = [int(model.jnt_dofadr[j]) for j in joint_ids]
    return body_ids, dof_ids


def _snapshot(model: mujoco.MjModel) -> Dict[str, np.ndarray]:
    """원래 물리 파라미터를 복사해 둡니다."""
    return {
        "mass": model.body_mass.copy(),
        "inertia": model.body_inertia.copy(),
        "armature": model.dof_armature.copy(),
        "damping": model.dof_damping.copy(),
    }


def _apply_scales(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    original: Dict[str, np.ndarray],
    body_ids: List[int],
    dof_ids: List[int],
    mass_scale: float,
    damping_scale: float,
) -> None:
    """원래 값에서 시작해 mass(관성)/damping 배율을 적용합니다. 학습과 평가가 같은 함수를 씁니다."""
    model.body_mass[:] = original["mass"]
    model.body_inertia[:] = original["inertia"]
    model.dof_armature[:] = original["armature"]
    model.dof_damping[:] = original["damping"]

    for b in body_ids:
        model.body_mass[b] = original["mass"][b] * mass_scale
        model.body_inertia[b] = original["inertia"][b] * mass_scale
    for d in dof_ids:
        model.dof_armature[d] = original["armature"][d] * mass_scale
        model.dof_damping[d] = original["damping"][d] * damping_scale

    # MuJoCo 파생 상수 갱신 (data 상태를 바꿀 수 있으므로 호출 후 env.reset()을 해야 합니다)
    mujoco.mj_setConst(model, data)


def set_physics_params(env: gym.Env, mass_scale: float, damping_scale: float) -> None:
    """
    평가용: 환경에 고정 mass(관성)/damping 배율을 적용합니다.
    호출할 때마다 최초 원본값 기준으로 다시 적용되므로 누적되지 않습니다.
    적용 후에는 반드시 env.reset()을 호출하세요.
    """
    base = env.unwrapped
    if not hasattr(base, "_dr_original_params"):
        base._dr_original_params = _snapshot(base.model)
        base._dr_ids = _resolve_ids(base.model)
    body_ids, dof_ids = base._dr_ids
    _apply_scales(
        base.model, base.data, base._dr_original_params, body_ids, dof_ids,
        mass_scale, damping_scale,
    )


class DomainRandomizationWrapper(gym.Wrapper):
    """에피소드마다 mass(관성)/damping 배율을 균등분포에서 샘플링합니다."""

    def __init__(
        self,
        env,
        randomize_mass=False,
        randomize_damping=False,
        mass_range=(0.8, 1.2),
        damping_range=(0.5, 1.5),
    ):
        super().__init__(env)

        self.base_env = env.unwrapped
        self.model = self.base_env.model
        self.data = self.base_env.data

        self.randomize_mass = randomize_mass
        self.randomize_damping = randomize_damping

        self.mass_range = mass_range
        self.damping_range = damping_range

        # 난수 생성기 초기화
        self.rng = np.random.default_rng()

        # 원래 물리 파라미터 저장
        self.original = _snapshot(self.model)
        self.original_mass = self.original["mass"]
        self.original_inertia = self.original["inertia"]
        self.original_armature = self.original["armature"]
        self.original_damping = self.original["damping"]

        # 변경 대상 Body ID / DOF 주소
        self.body_ids, self.dof_ids = _resolve_ids(self.model)

        # 현재 에피소드 배율 (로그/테스트용)
        self.current_mass_scale = 1.0
        self.current_damping_scale = 1.0

    def reset(self, *, seed=None, options=None):

        # Seed 설정
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        mass_scale = self.rng.uniform(*self.mass_range) if self.randomize_mass else 1.0
        damping_scale = self.rng.uniform(*self.damping_range) if self.randomize_damping else 1.0

        _apply_scales(
            self.model, self.data, self.original, self.body_ids, self.dof_ids,
            mass_scale, damping_scale,
        )
        self.current_mass_scale = mass_scale
        self.current_damping_scale = damping_scale

        # 환경 초기화
        return self.env.reset(seed=seed, options=options)
