"""
12개 PPO 모델(fixed, mass_dr, damping_dr, combined_dr x seed 42, 43, 44)을
T1~T5 물리 테스트 환경에서 평가하고 결과를 CSV로 저장하는 스크립트.

- 물리 변화는 envs/domain_randomization.set_physics_params를 사용해 학습과 같은 방식으로 적용합니다.
  (mass_scale = 링크 질량·링크 관성·관절 armature 배율, damping_scale = 관절 감쇠 배율)
- 모든 모델(A~D)·모든 테스트(T1~T5)가 같은 에피소드 시드(--eval-seed부터 episodes개)를 사용하므로
  같은 목표 위치 집합에 대한 짝지은 비교(paired comparison)가 됩니다.
- --dr-tag v2(기본값)이면 mass_dr/combined_dr는 models/{exp}/{steps}_v2/ 에서,
  fixed/damping_dr은 models/{exp}/{steps}/ 에서 불러오고 결과는 results/evaluation_t1_t5_{steps}_v2/ 에 저장합니다.

실행 예:
    python -m evaluation.evaluate_all --episodes 100 --steps 500k
    python -m evaluation.evaluate_all --episodes 100 --steps 300k
    python -m evaluation.evaluate_all --episodes 100 --steps 500k --dr-tag ""   # 기존(v1) 모델 재평가
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from envs.domain_randomization import set_physics_params

EXPERIMENTS: List[str] = ["fixed", "mass_dr", "damping_dr", "combined_dr"]
SEEDS: List[int] = [42, 43, 44]

# Mass(관성) DR을 사용하는 실험: DR 버전 태그가 붙은 폴더에서 모델을 불러옵니다.
MASS_DR_EXPERIMENTS = {"mass_dr", "combined_dr"}

# 모든 모델·테스트 환경이 공유하는 평가 에피소드 시드 시작값 (목표 위치 집합 고정)
EVAL_BASE_SEED: int = 100_000

# T1: Nominal, T2: Mass shift, T3: Damping shift,
# T4: Combined in-distribution shift, T5: Out-of-distribution stress test
TEST_ENVS: List[Dict[str, Any]] = [
    {"test_id": "T1", "test_name": "nominal", "mass_scale": 1.0, "damping_scale": 1.0},
    {"test_id": "T2", "test_name": "mass_shift", "mass_scale": 1.15, "damping_scale": 1.0},
    {"test_id": "T3", "test_name": "damping_shift", "mass_scale": 1.0, "damping_scale": 1.4},
    {"test_id": "T4", "test_name": "combined_in_dist", "mass_scale": 1.15, "damping_scale": 1.4},
    {"test_id": "T5", "test_name": "ood_stress", "mass_scale": 1.3, "damping_scale": 1.75},
]


def find_model_path(models_root: Path, experiment: str, seed: int, steps: str) -> Optional[Path]:
    """지정한 학습 스텝(예: '300k', '500k') 폴더의 모델만 탐색합니다. 다른 스텝 폴더는 선택하지 않습니다."""
    exp_dir = models_root / experiment
    step_dir = exp_dir / steps / f"seed_{seed}"

    candidates = [
        step_dir / f"ppo_reacher_{experiment}_{seed}.zip",
        step_dir / "best_model.zip",
        step_dir / "final_model.zip",
        step_dir / "model.zip",
    ]
    for path in candidates:
        if path.exists() and "10k" not in path.parts:
            return path

    if step_dir.exists():
        zips = sorted(p for p in step_dir.rglob("*.zip") if "10k" not in p.parts)
        if zips:
            return zips[0]

    exp_step_dir = exp_dir / steps
    if exp_step_dir.exists():
        zips = sorted(
            p for p in exp_step_dir.rglob("*.zip")
            if "10k" not in p.parts and str(seed) in p.stem
        )
        if zips:
            return zips[0]

    return None


def compute_target_distance(env: gym.Env, obs: np.ndarray) -> float:
    """관측값 또는 MuJoCo body 좌표에서 끝단(fingertip)과 목표(target) 간 거리를 계산합니다."""
    unwrapped = env.unwrapped
    data = getattr(unwrapped, "data", None)
    model = getattr(unwrapped, "model", None)

    if data is not None and model is not None:
        try:
            import mujoco  # type: ignore

            tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fingertip")
            target_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")
            if tip_id >= 0 and target_id >= 0:
                diff = data.xpos[tip_id] - data.xpos[target_id]
                return float(np.linalg.norm(diff[:2]))
        except Exception:
            pass

    # Gymnasium Reacher 표준 관측 벡터 fallback:
    # [cos(q1), cos(q2), sin(q1), sin(q2), target_x, target_y, qdot1, qdot2, dx, dy]
    arr = np.asarray(obs, dtype=np.float64).ravel()
    if arr.size >= 10:
        return float(np.linalg.norm(arr[8:10]))
    return float("nan")


def evaluate_single_condition(
    model: PPO,
    env_id: str,
    mass_scale: float,
    damping_scale: float,
    num_episodes: int,
    success_threshold: float,
    base_seed: int,
) -> List[Dict[str, Any]]:
    """
    단일 (모델, 테스트 환경) 조건에서 num_episodes 롤아웃을 수행합니다.
    물리 파라미터는 조건마다 고정이므로 롤아웃 전에 한 번 적용하고, 에피소드 ep는 seed=base_seed+ep로 reset합니다.
    """
    env = gym.make(env_id)
    episode_rows: List[Dict[str, Any]] = []

    try:
        set_physics_params(env, mass_scale=mass_scale, damping_scale=damping_scale)

        for ep in range(num_episodes):
            obs, _ = env.reset(seed=base_seed + ep)

            total_reward = 0.0
            distances: List[float] = []
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                distances.append(compute_target_distance(env, obs))

            min_dist = float(np.nanmin(distances)) if distances else float("nan")
            final_dist = float(distances[-1]) if distances else float("nan")
            success = bool(min_dist <= success_threshold)

            episode_rows.append(
                {
                    "episode": ep + 1,
                    "episode_reward": total_reward,
                    "min_distance": min_dist,
                    "final_distance": final_dist,
                    "success": int(success),
                }
            )
    finally:
        env.close()

    return episode_rows


def compute_degradation(nominal_sr: float, test_sr: float) -> Tuple[float, float]:
    """
    T1(기본 환경) 성공률 대비 성능 저하율(%)과 성공률 차이(%p)를 반환합니다.
    - degradation_pct: ((SR_nominal - SR_test) / SR_nominal) * 100 (SR_nominal == 0이면 NaN)
    - sr_diff_pp: SR_test - SR_nominal (단위: %p, 음수면 하락)
    """
    sr_diff_pp = test_sr - nominal_sr
    if nominal_sr <= 0.0:
        return float("nan"), sr_diff_pp
    degradation_pct = ((nominal_sr - test_sr) / nominal_sr) * 100.0
    return degradation_pct, sr_diff_pp


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate A-D PPO models on T1-T5 environments.")
    parser.add_argument("--env-id", type=str, default="Reacher-v5", help="Gymnasium Reacher env ID")
    parser.add_argument("--models-dir", type=str, default="models", help="Root models directory")
    parser.add_argument("--results-dir", type=str, default="results", help="Root results directory")
    parser.add_argument("--episodes", type=int, default=100, help="Episodes per test condition")
    parser.add_argument("--threshold", type=float, default=0.05, help="Success distance threshold (m)")
    parser.add_argument("--steps", type=str, default="300k",
                        help="평가할 모델의 학습 스텝 폴더명 (예: 300k, 500k)")
    parser.add_argument("--dr-tag", type=str, default="v2",
                        help="mass_dr/combined_dr 모델 폴더 접미사 (예: v2 -> 500k_v2). 빈 문자열이면 기존 폴더 사용")
    parser.add_argument("--eval-seed", type=int, default=EVAL_BASE_SEED,
                        help="모든 모델·테스트 환경이 공유하는 평가 에피소드 시드 시작값")
    args = parser.parse_args()

    models_root = Path(args.models_dir)
    results_root = Path(args.results_dir)
    run_name = f"{args.steps}_{args.dr_tag}" if args.dr_tag else args.steps
    out_dir = results_root / f"evaluation_t1_t5_{run_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] eval episode seeds: {args.eval_seed} ~ {args.eval_seed + args.episodes - 1} (shared by all models/tests)")
    all_episode_records: List[Dict[str, Any]] = []
    per_seed_records: List[Dict[str, Any]] = []

    for exp in EXPERIMENTS:
        for seed in SEEDS:
            model_steps = run_name if exp in MASS_DR_EXPERIMENTS else args.steps
            model_path = find_model_path(models_root, exp, seed, model_steps)
            if model_path is None:
                print(f"[WARN] Model not found for experiment='{exp}', seed={seed}, steps={model_steps} -> skipped")
                continue

            print(f"[INFO] Loading model: {model_path}")
            model = PPO.load(str(model_path), device="auto")

            seed_env_summaries: List[Dict[str, Any]] = []
            for t_cfg in TEST_ENVS:
                ep_rows = evaluate_single_condition(
                    model=model,
                    env_id=args.env_id,
                    mass_scale=float(t_cfg["mass_scale"]),
                    damping_scale=float(t_cfg["damping_scale"]),
                    num_episodes=args.episodes,
                    success_threshold=args.threshold,
                    base_seed=args.eval_seed,
                )

                for r in ep_rows:
                    all_episode_records.append(
                        {
                            "train_steps": run_name,
                            "experiment": exp,
                            "seed": seed,
                            "test_id": t_cfg["test_id"],
                            "test_name": t_cfg["test_name"],
                            "mass_scale": t_cfg["mass_scale"],
                            "damping_scale": t_cfg["damping_scale"],
                            **r,
                        }
                    )

                rewards = np.array([r["episode_reward"] for r in ep_rows], dtype=np.float64)
                min_dists = np.array([r["min_distance"] for r in ep_rows], dtype=np.float64)
                final_dists = np.array([r["final_distance"] for r in ep_rows], dtype=np.float64)
                successes = np.array([r["success"] for r in ep_rows], dtype=np.float64)

                seed_env_summaries.append(
                    {
                        "train_steps": run_name,
                        "experiment": exp,
                        "seed": seed,
                        "test_id": t_cfg["test_id"],
                        "test_name": t_cfg["test_name"],
                        "mass_scale": t_cfg["mass_scale"],
                        "damping_scale": t_cfg["damping_scale"],
                        "episodes": args.episodes,
                        "success_rate_pct": float(np.mean(successes) * 100.0),
                        "mean_reward": float(np.mean(rewards)),
                        "std_reward": float(np.std(rewards)),
                        "mean_min_distance": float(np.nanmean(min_dists)),
                        "mean_final_distance": float(np.nanmean(final_dists)),
                    }
                )

            nominal_row = next((s for s in seed_env_summaries if s["test_id"] == "T1"), None)
            nominal_sr = nominal_row["success_rate_pct"] if nominal_row is not None else float("nan")

            for s in seed_env_summaries:
                deg_pct, sr_diff_pp = compute_degradation(nominal_sr, s["success_rate_pct"])
                s["degradation_pct"] = deg_pct
                s["sr_diff_pp"] = sr_diff_pp
                per_seed_records.append(s)

    if not per_seed_records:
        print("[ERROR] No models were evaluated. Check models/ directory paths.")
        return

    episodes_df = pd.DataFrame(all_episode_records)
    per_seed_df = pd.DataFrame(per_seed_records)

    summary_df = (
        per_seed_df.groupby(
            ["train_steps", "experiment", "test_id", "test_name", "mass_scale", "damping_scale"],
            as_index=False,
        )
        .agg(
            num_seeds=("seed", "count"),
            success_rate_mean=("success_rate_pct", "mean"),
            success_rate_std=("success_rate_pct", "std"),
            mean_reward_mean=("mean_reward", "mean"),
            mean_reward_std=("mean_reward", "std"),
            mean_min_dist_mean=("mean_min_distance", "mean"),
            mean_min_dist_std=("mean_min_distance", "std"),
            mean_final_dist_mean=("mean_final_distance", "mean"),
            mean_final_dist_std=("mean_final_distance", "std"),
            degradation_pct_mean=("degradation_pct", "mean"),
            degradation_pct_std=("degradation_pct", "std"),
            sr_diff_pp_mean=("sr_diff_pp", "mean"),
            sr_diff_pp_std=("sr_diff_pp", "std"),
        )
    )

    episodes_csv = out_dir / "t1_t5_episodes.csv"
    per_seed_csv = out_dir / "t1_t5_per_seed.csv"
    summary_csv = out_dir / "t1_t5_summary.csv"

    episodes_df.to_csv(episodes_csv, index=False, encoding="utf-8-sig")
    per_seed_df.to_csv(per_seed_csv, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    print("\n[DONE] Saved evaluation CSVs:")
    print(f"  - {episodes_csv}")
    print(f"  - {per_seed_csv}")
    print(f"  - {summary_csv}")


if __name__ == "__main__":
    main()