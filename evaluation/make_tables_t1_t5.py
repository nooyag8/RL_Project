"""
T1~T5 평가 결과 CSV(t1_t5_per_seed.csv)를 읽어 보고서용 표(시드 평균 ± 표준편차)를 만드는 스크립트.

t1_t5_per_seed.csv의 degradation_pct는 성공률 기준이므로, 여기서 시드별 T1 대비
Reward 저하율과 Min Distance 저하율을 새로 계산합니다. (양수 = 악화, 음수 = 개선)

출력 (results/evaluation_t1_t5_{steps}/tables/):
    table_reward.csv, table_min_distance.csv, table_success_rate.csv,
    table_reward_degradation.csv, table_mindist_degradation.csv, table_success_degradation.csv,
    seed_wins_success_rate.csv, t1_t5_per_seed_with_degradation.csv

실행 예:
    python -m evaluation.make_tables_t1_t5 --steps 500k
    python -m evaluation.make_tables_t1_t5 --steps 300k
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

EXP_ORDER: List[str] = ["fixed", "mass_dr", "damping_dr", "combined_dr"]
EXP_LABELS: Dict[str, str] = dict(zip(EXP_ORDER, "ABCD"))
TEST_ORDER: List[str] = ["T1", "T2", "T3", "T4", "T5"]

# 시드별 우열 비교 쌍 (앞 그룹 vs 뒤 그룹)
WIN_PAIRS: List[Tuple[str, str]] = [
    ("mass_dr", "fixed"),
    ("damping_dr", "fixed"),
    ("combined_dr", "fixed"),
    ("combined_dr", "mass_dr"),
    ("combined_dr", "damping_dr"),
]


def add_degradation_columns(ps: pd.DataFrame) -> pd.DataFrame:
    """시드별 T1 값을 기준으로 Reward / Min Distance 저하율(%)을 추가합니다."""
    base = (
        ps[ps.test_id == "T1"][["experiment", "seed", "mean_reward", "mean_min_distance"]]
        .rename(columns={"mean_reward": "reward_t1", "mean_min_distance": "min_distance_t1"})
    )
    out = ps.merge(base, on=["experiment", "seed"], how="left", validate="many_to_one")
    if out[["reward_t1", "min_distance_t1"]].isna().any().any():
        raise ValueError("일부 (experiment, seed)에 T1 결과가 없습니다.")

    # Reward는 음수이므로 abs로 나눠 부호 유지: 보상이 줄면(더 음수) 양수 = 악화
    out["reward_deg_pct"] = (out.reward_t1 - out.mean_reward) / out.reward_t1.abs() * 100.0
    # 거리는 낮을수록 좋으므로 증가하면 양수 = 악화
    out["mindist_deg_pct"] = (
        (out.mean_min_distance - out.min_distance_t1) / out.min_distance_t1 * 100.0
    )
    return out


def mean_std_table(ps: pd.DataFrame, col: str, decimals: int = 2) -> pd.DataFrame:
    """experiment(A~D) x test_id(T1~T5) 표를 'mean ± std' 문자열로 만듭니다. std는 표본표준편차(ddof=1)."""
    g = ps.groupby(["experiment", "test_id"])[col].agg(["mean", "std"]).reset_index()
    g["cell"] = [f"{m:.{decimals}f} ± {s:.{decimals}f}" for m, s in zip(g["mean"], g["std"])]
    t = g.pivot(index="experiment", columns="test_id", values="cell").reindex(
        index=EXP_ORDER, columns=TEST_ORDER
    )
    t.index = [EXP_LABELS[e] for e in t.index]
    t.index.name = "model"
    return t


def seed_wins(ps: pd.DataFrame, col: str = "success_rate_pct") -> pd.DataFrame:
    """같은 시드 번호끼리 비교해 앞 그룹이 높은/같은/낮은 시드 수를 T별로 셉니다 ('승/무/패')."""
    piv = ps.pivot_table(index=["seed", "test_id"], columns="experiment", values=col)
    rows = {}
    for a, b in WIN_PAIRS:
        win = (piv[a] > piv[b]).groupby("test_id").sum()
        tie = (piv[a] == piv[b]).groupby("test_id").sum()
        loss = (piv[a] < piv[b]).groupby("test_id").sum()
        rows[f"{EXP_LABELS[a]} vs {EXP_LABELS[b]}"] = {
            t: f"{win[t]}/{tie[t]}/{loss[t]}" for t in TEST_ORDER
        }
    out = pd.DataFrame(rows).T
    out.index.name = "pair (win/tie/loss)"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build T1-T5 report tables (seed mean ± std).")
    parser.add_argument(
        "--steps",
        type=str,
        default="300k",
        help="학습 스텝 (예: 300k, 500k). results/evaluation_t1_t5_{steps}를 읽습니다.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="결과 폴더를 직접 지정할 때 사용 (지정하면 --steps 기반 경로보다 우선)",
    )
    args = parser.parse_args()

    if args.results_dir is not None:
        res_dir = Path(args.results_dir)
    else:
        res_dir = Path("results") / f"evaluation_t1_t5_{args.steps}"

    ps = pd.read_csv(res_dir / "t1_t5_per_seed.csv")
    ps = add_degradation_columns(ps)

    out_dir = res_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    tables: Dict[str, pd.DataFrame] = {
        "reward": mean_std_table(ps, "mean_reward", 2),
        "min_distance": mean_std_table(ps, "mean_min_distance", 4),
        "success_rate": mean_std_table(ps, "success_rate_pct", 2),
        "reward_degradation": mean_std_table(ps, "reward_deg_pct", 2),
        "mindist_degradation": mean_std_table(ps, "mindist_deg_pct", 2),
        "success_degradation": mean_std_table(ps, "degradation_pct", 2),
    }
    for name, t in tables.items():
        t.to_csv(out_dir / f"table_{name}.csv", encoding="utf-8-sig")
        print(f"\n[{name}]\n{t.to_string()}")

    wins = seed_wins(ps, "success_rate_pct")
    wins.to_csv(out_dir / "seed_wins_success_rate.csv", encoding="utf-8-sig")
    print("\n[시드별 우열 (Success Rate): 3개 시드 중 앞 그룹 기준 승/무/패]")
    print("※ 같은 학습 시드 번호끼리의 비교이며 통계적 짝비교가 아닙니다. 참고용.")
    print(wins.to_string())

    ps.to_csv(out_dir / "t1_t5_per_seed_with_degradation.csv", index=False, encoding="utf-8-sig")
    print("\n[DONE] Saved tables to:", out_dir)


if __name__ == "__main__":
    main()
