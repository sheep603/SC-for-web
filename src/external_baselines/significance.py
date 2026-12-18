"""Paired significance tests for the Web external-baseline retrieval metrics.

Uses the saved per-query expected retrieval values from the same evaluator as
the external baseline results. Comparisons are paired by query_index and
matched on budget: external baseline minus Proposed secrecy-aware finite SC.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results" / "external_baselines"
INPUT = RESULTS / "external_baselines_per_query.csv"
SUMMARY = RESULTS / "external_baselines_summary.csv"
OUT_CSV = RESULTS / "external_retrieval_significance.csv"
OUT_MD = RESULTS / "external_retrieval_significance.md"
RNG_SEED = 20261218
BOOTSTRAP_REPS = 20000
PERMUTATION_REPS = 20000
METRICS = {
    "MRR@31": "Bob_MRR@31",
    "R@10": "Bob_Recall@10",
    "NDCG@10": "Bob_NDCG@10",
}


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in original order."""
    n = len(p_values)
    order = np.argsort(p_values)
    adjusted_sorted = np.maximum.accumulate(
        [(n - i) * p_values[j] for i, j in enumerate(order)]
    )
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    output = np.empty(n, dtype=float)
    for rank, original_idx in enumerate(order):
        output[original_idx] = adjusted_sorted[rank]
    return output.tolist()


def main() -> None:
    per_query = load_csv(INPUT)
    summary = load_csv(SUMMARY)
    proposed_by_budget = {
        float(r["budget"]): r
        for r in summary
        if r["model_key"] == "proposed_secrecy_aware_finite"
    }
    grouped: dict[tuple[str, float], dict[int, dict[str, str]]] = {}
    for row in per_query:
        if row["family"] != "external_baseline":
            continue
        key = (row["model"], float(row["budget"]))
        grouped.setdefault(key, {})[int(row["query_index"])] = row
    baselines = sorted({model for model, _ in grouped})
    budgets = sorted(proposed_by_budget)
    rng = np.random.default_rng(RNG_SEED)
    output = []

    for model in baselines:
        for budget in budgets:
            key = (model, budget)
            if key not in grouped:
                continue
            ext = grouped[key]
            prop = {
                int(r["query_index"]): r
                for r in per_query
                if r["family"] == "paper_reference"
                and r["model_key"] == "proposed_secrecy_aware_finite"
                and float(r["budget"]) == budget
            }
            common = sorted(set(ext) & set(prop))
            if len(common) != len(ext) or len(common) != len(prop):
                raise ValueError(f"Unmatched query IDs for {model}, budget={budget}")
            if common != list(range(len(common))):
                raise ValueError(f"Unexpected query index range for {model}, budget={budget}")
            for metric, field in METRICS.items():
                ext_values = np.array([float(ext[i][field]) for i in common])
                prop_values = np.array([float(prop[i][field]) for i in common])
                diff = ext_values - prop_values
                n = len(diff)
                # Paired percentile bootstrap: resample the matched queries.
                boot_idx = rng.integers(0, n, size=(BOOTSTRAP_REPS, n))
                boot_means = diff[boot_idx].mean(axis=1)
                ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
                # Paired randomization/sign-flip test on query-level differences.
                permuted = diff[None, :] * rng.choice(
                    np.array([-1.0, 1.0]), size=(PERMUTATION_REPS, n)
                )
                perm_means = permuted.mean(axis=1)
                observed = abs(float(diff.mean()))
                p_perm = (1 + int(np.count_nonzero(np.abs(perm_means) >= observed))) / (PERMUTATION_REPS + 1)
                output.append({
                    "external_model": model,
                    "budget": budget,
                    "metric": metric,
                    "n_paired_queries": n,
                    "external_mean": float(ext_values.mean()),
                    "proposed_mean": float(prop_values.mean()),
                    "mean_difference_external_minus_proposed": float(diff.mean()),
                    "paired_bootstrap_95CI_low": float(ci_low),
                    "paired_bootstrap_95CI_high": float(ci_high),
                    "paired_permutation_p_two_sided": float(p_perm),
                })

    # Control family-wise error across all 15 matched comparisons within each metric.
    for metric in METRICS:
        indices = [i for i, r in enumerate(output) if r["metric"] == metric]
        adjusted = holm_adjust([output[i]["paired_permutation_p_two_sided"] for i in indices])
        for i, p_adj in zip(indices, adjusted):
            output[i]["holm_adjusted_p_within_metric"] = p_adj
            output[i]["significant_at_0.05_after_holm"] = p_adj < 0.05

    RESULTS.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)

    lines = [
        "# Paired Significance Tests for External Web Retrieval Baselines", "",
        "The existing evaluator stores one expected retrieval score per test query. For each query, it averages the rank metric over Bob's exact discrete-channel output distribution; the reported system score is the mean over the 1,800 held-out queries. MRR@31 is $1/r$ for the positive passage's rank $r$ in the fixed 31-candidate list; R@10 is $\\mathbb{1}[r\\le10]$; NDCG@10 is $1/\\log_2(r+1)$ for $r\\le10$ and zero otherwise. With one relevant passage, this is the standard binary relevance NDCG@10.", "",
        "At each matched budget, each external adapter is compared with Proposed secrecy-aware finite SC on identical query indices. The reported difference is external minus proposed. Confidence intervals use a paired query bootstrap (20,000 resamples); p-values use a two-sided paired sign-flip randomization test (20,000 permutations). Holm correction is applied to the 15 external-versus-proposed tests within each metric. These tests quantify query-sample uncertainty for the saved deterministic, channel-expected outputs; they do not measure variation across independently trained model seeds or turn adapted baselines into faithful reproductions.", "",
        "| Budget | External baseline | Metric | n | External mean | Proposed mean | Paired difference | Paired bootstrap 95% CI | Permutation $p$ | Holm $p$ | Significant after Holm? |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in output:
        lines.append(
            f"| {r['budget']:.2f} | {r['external_model']} | {r['metric']} | {r['n_paired_queries']} | "
            f"{r['external_mean']:.4f} | {r['proposed_mean']:.4f} | {r['mean_difference_external_minus_proposed']:+.4f} | "
            f"[{r['paired_bootstrap_95CI_low']:+.4f}, {r['paired_bootstrap_95CI_high']:+.4f}] | "
            f"{r['paired_permutation_p_two_sided']:.5g} | {r['holm_adjusted_p_within_metric']:.5g} | "
            f"{'Yes' if r['significant_at_0.05_after_holm'] else 'No'} |"
        )
    lines += [
        "", "The CSV contains the full precision results. Positive differences favor the external adapter on that retrieval metric; negative differences favor the proposed method. Because the external methods are interface adaptations, interpret these as paired tests of the evaluated adapters under this protocol, not as statistical evidence about the full published architectures.", "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(output)} paired tests to {OUT_CSV}")
    print(OUT_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
