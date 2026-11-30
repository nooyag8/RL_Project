"""
논문 IV-C(Seed-Level Analysis)의 통계 검정과 짝지은 비교 표(Table VII)를 재현하는 스크립트.

입력: evaluate_all.py가 만든 results/evaluation_t1_t5_{steps}_v2/ 의
      t1_t5_per_seed.csv, t1_t5_episodes.csv
출력: results/stats/ 아래 CSV 2개
  - model_comparison.csv : 두 모델(기본 Fixed vs Mass DR)의 T1/T5 성공률 비교
                           (에피소드 통합 두 비율 z-검정, seed 단위 Welch t-검정, seed별 승패)
  - paired_comparison.csv: 모델별 T1 대비 T3/T5 짝지은 비교
                           (잃은:얻은 에피소드 수, seed별 내역, 세 seed 통합 정확 McNemar 검정)

외부 통계 패키지(scipy) 없이 동작하도록 분포 함수를 직접 구현했습니다.

실행 예:
    python -m evaluation.stats_tests
    python -m evaluation.stats_tests --steps 300k_v2 500k_v2 --model-a fixed --model-b mass_dr
"""

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

EXPERIMENTS: List[str] = ["fixed", "mass_dr", "damping_dr", "combined_dr"]
SEEDS: List[int] = [42, 43, 44]


# ------------------------------------------------------------
# 분포 함수
# ------------------------------------------------------------

def normal_two_sided_p(z: float) -> float:
    """표준정규분포의 양측 p-value."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 1e-12) -> float:
    """정규화 불완전 베타 함수의 연분수 전개 (Numerical Recipes)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_beta(a: float, b: float, x: float) -> float:
    """정규화 불완전 베타 함수 I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(ln_front) * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    """자유도 df인 t분포의 양측 p-value."""
    return regularized_beta(df / 2.0, 0.5, df / (df + t * t))


def binom_two_sided_p(k: int, n: int) -> float:
    """p=0.5 이항분포의 양측 정확 p-value (정확 McNemar 검정)."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


# ------------------------------------------------------------
# 검정
# ------------------------------------------------------------

def two_proportion_z(succ_a: int, n_a: int, succ_b: int, n_b: int) -> Tuple[float, float]:
    """에피소드를 통합한 두 비율 z-검정 (합동 분산). (z, p)를 반환합니다. z>0이면 b가 높음."""
    p_pool = (succ_a + succ_b) / (n_a + n_b)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_a + 1.0 / n_b))
    if se == 0.0:
        return 0.0, 1.0
    z = (succ_b / n_b - succ_a / n_a) / se
    return z, normal_two_sided_p(z)


def welch_t(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    """seed 단위 Welch t-검정. (t, df, p)를 반환합니다. t>0이면 b가 높음."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    if se == 0.0:
        return 0.0, float("nan"), 1.0
    t = (b.mean() - a.mean()) / se
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return t, df, t_two_sided_p(t, df)


def model_comparison(per_seed: pd.DataFrame, episodes: pd.DataFrame, steps: str,
                     model_a: str, model_b: str, tests: List[str]) -> List[Dict]:
    rows = []
    for test_id in tests:
        ea = episodes[(episodes.experiment == model_a) & (episodes.test_id == test_id)]
        eb = episodes[(episodes.experiment == model_b) & (episodes.test_id == test_id)]
        z, p_z = two_proportion_z(int(ea.success.sum()), len(ea), int(eb.success.sum()), len(eb))

        sa = per_seed[(per_seed.experiment == model_a) & (per_seed.test_id == test_id)].set_index("seed").success_rate_pct
        sb = per_seed[(per_seed.experiment == model_b) & (per_seed.test_id == test_id)].set_index("seed").success_rate_pct
        sa, sb = sa.loc[SEEDS], sb.loc[SEEDS]
        t, df, p_t = welch_t(sa.to_numpy(float), sb.to_numpy(float))
        wins = int((sb > sa).sum())
        losses = int((sb < sa).sum())

        rows.append({
            "train_steps": steps, "test_id": test_id, "model_a": model_a, "model_b": model_b,
            "sr_a_pct": round(sa.mean(), 2), "sr_b_pct": round(sb.mean(), 2),
            "z": round(z, 2), "p_z": round(p_z, 4),
            "welch_t": round(t, 2), "welch_df": round(df, 2), "p_welch": round(p_t, 4),
            "seed_wins_b": wins, "seed_losses_b": losses,
        })
    return rows


def paired_comparison(episodes: pd.DataFrame, steps: str, tests: List[str]) -> List[Dict]:
    rows = []
    for exp in EXPERIMENTS:
        sub = episodes[episodes.experiment == exp]
        if sub.empty:
            continue
        wide = sub.pivot_table(index=["seed", "episode"], columns="test_id", values="success")
        for test_id in tests:
            lost = (wide["T1"] == 1) & (wide[test_id] == 0)
            gained = (wide["T1"] == 0) & (wide[test_id] == 1)
            n_lost, n_gained = int(lost.sum()), int(gained.sum())
            per_seed = " / ".join(f"{int(lost.loc[s].sum())}:{int(gained.loc[s].sum())}" for s in SEEDS)
            rows.append({
                "train_steps": steps, "experiment": exp, "comparison": f"T1->{test_id}",
                "lost": n_lost, "gained": n_gained,
                "lost_gained": f"{n_lost}:{n_gained}",
                "per_seed_42_43_44": per_seed,
                "p_mcnemar_exact": round(binom_two_sided_p(n_lost, n_lost + n_gained), 4),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Statistical tests for the T1-T5 evaluation results.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--steps", type=str, nargs="+", default=["300k_v2", "500k_v2"],
                        help="evaluation_t1_t5_{steps} 폴더 이름의 접미사")
    parser.add_argument("--model-a", type=str, default="fixed")
    parser.add_argument("--model-b", type=str, default="mass_dr")
    parser.add_argument("--compare-tests", type=str, nargs="+", default=["T1", "T5"])
    parser.add_argument("--paired-tests", type=str, nargs="+", default=["T3", "T5"])
    parser.add_argument("--out-dir", type=str, default="results/stats")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmp_rows: List[Dict] = []
    paired_rows: List[Dict] = []
    for steps in args.steps:
        src = Path(args.results_dir) / f"evaluation_t1_t5_{steps}"
        per_seed = pd.read_csv(src / "t1_t5_per_seed.csv")
        episodes = pd.read_csv(src / "t1_t5_episodes.csv")
        cmp_rows += model_comparison(per_seed, episodes, steps, args.model_a, args.model_b, args.compare_tests)
        paired_rows += paired_comparison(episodes, steps, args.paired_tests)

    cmp_df = pd.DataFrame(cmp_rows)
    paired_df = pd.DataFrame(paired_rows)
    cmp_df.to_csv(out_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")
    paired_df.to_csv(out_dir / "paired_comparison.csv", index=False, encoding="utf-8-sig")

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("===== Model comparison =====")
        print(cmp_df.to_string(index=False))
        print("\n===== Paired comparison (T1 vs test) =====")
        print(paired_df.to_string(index=False))
    print(f"\n[DONE] Saved to: {out_dir}")


if __name__ == "__main__":
    main()
