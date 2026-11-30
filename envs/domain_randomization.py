from typing import Dict, List, Tuple

import gymnasium as gym
import mujoco
import numpy as np

BODY_NAMES: Tuple[str, ...] = ("body0", "body1")
JOINT_NAMES: Tuple[str, ...] = ("joint0", "joint1")


def _resolve_ids(model: mujoco.MjModel) -> Tuple[List[int], List[int]]:
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in BODY_NAMES]
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
    if any(i < 0 for i in body_ids):
        raise ValueError("Reacher body name not found.")
    if any(i < 0 for i in joint_ids):
        raise ValueError("Reacher joint name not found.")
    dof_ids = [int(model.jnt_dofadr[j]) for j in joint_ids]
    return body_ids, dof_ids


def _snapshot(model: mujoco.MjModel) -> Dict[str, np.ndarray]:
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

    mujoco.mj_setConst(model, data)


def set_physics_params(env: gym.Env, mass_scale: float, damping_scale: float) -> None:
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

        self.rng = np.random.default_rng()

        self.original = _snapshot(self.model)
        self.original_mass = self.original["mass"]
        self.original_inertia = self.original["inertia"]
        self.original_armature = self.original["armature"]
        self.original_damping = self.original["damping"]

        self.body_ids, self.dof_ids = _resolve_ids(self.model)

        self.current_mass_scale = 1.0
        self.current_damping_scale = 1.0

    def reset(self, *, seed=None, options=None):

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

        return self.env.reset(seed=seed, options=options)
