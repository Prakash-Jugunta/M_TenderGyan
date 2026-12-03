"""Explainable paired statistics: tender-level unit, Wilcoxon, Holm, bootstrap CI."""
import random
import math
from itertools import combinations
from statistics import mean, median, stdev
from scipy.stats import wilcoxon

MODEL_NAMES = ["Gemini", "DeepSeek", "Sarvam"]


def bootstrap_mean_ci(values, iterations=10000, confidence=0.95, seed=20261130):
    values = list(values)
    if not values:
        return None
    if len(values) == 1:
        return [round(values[0], 4), round(values[0], 4)]
    rng = random.Random(seed)
    n = len(values)
    samples = []
    for _ in range(iterations):
        draw = [values[rng.randrange(n)] for _ in range(n)]
        samples.append(mean(draw))
    samples.sort()
    alpha = (1 - confidence) / 2
    lo = samples[max(0, int(alpha * iterations))]
    hi = samples[min(iterations - 1, int((1 - alpha) * iterations))]
    return [round(lo, 4), round(hi, 4)]


def holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values; controls family-wise error rate."""
    m = len(p_values)
    ordered = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [1.0] * m
    running = 0.0
    for rank, (original_index, p_value) in enumerate(ordered):
        candidate = min(1.0, (m - rank) * p_value)
        running = max(running, candidate)
        adjusted[original_index] = running
    return adjusted


def rank_biserial_from_differences(differences):
    """Matched-pairs rank-biserial correlation; magnitude describes paired effect size."""
    nonzero = [d for d in differences if d != 0]
    if not nonzero:
        return 0.0
    ranked = sorted((abs(d), i, d) for i, d in enumerate(nonzero))
    # Average ranks for ties.
    ranks = [0.0] * len(ranked)
    i = 0
    while i < len(ranked):
        j = i + 1
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j
    positive = sum(r for r, item in zip(ranks, ranked) if item[2] > 0)
    negative = sum(r for r, item in zip(ranks, ranked) if item[2] < 0)
    denom = positive + negative
    return round((positive - negative) / denom, 4) if denom else 0.0


def descriptive(values):
    vals = list(values)
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "ci95_mean": None}
    return {
        "n": len(vals),
        "mean": round(mean(vals), 4),
        "sd": round(stdev(vals), 4) if len(vals) > 1 else None,
        "ci95_mean": bootstrap_mean_ci(vals),
    }


def run_statistics(tender_rows, min_n=7):
    """Use only completed tenders with finite scores for all three candidates."""
    eligible = [
        row for row in tender_rows
        if row.get("status") == "completed"
        and row.get("comparison_eligible") is True
        and all(
            isinstance(row.get("model_scores", {}).get(model), (int, float))
            and math.isfinite(row["model_scores"][model])
            for model in MODEL_NAMES
        )
    ]
    result = {
        "unit_of_analysis": "one tender PDF; each tender contributes one paired score per candidate",
        "eligible_tenders": len(eligible),
        "min_n_for_inferential_tests": min_n,
        "model_descriptives": {},
        "pairwise_tests": [],
        "method_notes": [
            "Candidate score per tender is the weighted score from the single configured NVIDIA Nemotron judge.",
            "Pairwise tests use the same tenders for both models (paired design).",
            "Two-sided Wilcoxon signed-rank tests compare paired tender scores.",
            "Holm-Bonferroni adjusts the three pairwise p-values to control family-wise false positives.",
            "95% confidence intervals use a tender-level paired bootstrap; fields are not treated as independent samples.",
            "Statistical significance is not the same as practical importance or factual ground truth.",
        ],
    }
    for model in MODEL_NAMES:
        result["model_descriptives"][model] = descriptive([row["model_scores"][model] for row in eligible])
    if len(eligible) < min_n:
        result["status"] = f"Descriptive results only: {len(eligible)} complete tenders; at least {min_n} are required before this report runs inferential tests. This minimum is a cautious reporting rule, not a power calculation."
        return result

    raw_tests = []
    for model_a, model_b in combinations(MODEL_NAMES, 2):
        a = [row["model_scores"][model_a] for row in eligible]
        b = [row["model_scores"][model_b] for row in eligible]
        diffs = [x - y for x, y in zip(a, b)]
        if all(d == 0 for d in diffs):
            p_value = 1.0
            statistic = 0.0
        else:
            test = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox", method="auto")
            statistic, p_value = float(test.statistic), float(test.pvalue)
        raw_tests.append({
            "model_a": model_a,
            "model_b": model_b,
            "n_pairs": len(diffs),
            "mean_difference_a_minus_b": round(mean(diffs), 4),
            "median_difference_a_minus_b": round(median(diffs), 4),
            "difference_ci95": bootstrap_mean_ci(diffs, seed=20261130 + len(raw_tests)),
            "wilcoxon_statistic": round(statistic, 4),
            "p_value_raw": p_value,
            "effect_size_rank_biserial": rank_biserial_from_differences(diffs),
        })
    adjusted = holm_adjust([item["p_value_raw"] for item in raw_tests])
    for item, p_adj in zip(raw_tests, adjusted):
        item["p_value_holm"] = round(p_adj, 8)
        item["significant_at_0_05"] = p_adj < 0.05
        item["interpretation"] = (
            f"Evidence of a paired score difference: {item['model_a']} vs {item['model_b']}."
            if p_adj < 0.05 else
            f"No statistically significant difference detected between {item['model_a']} and {item['model_b']} at 0.05 after Holm correction."
        )
    result["pairwise_tests"] = raw_tests
    result["status"] = "Inferential tests calculated. Interpret alongside confidence intervals, effect sizes, sample size and judge reliability."
    result["significance_level"] = 0.05
    result["multiple_comparison_correction"] = "Holm-Bonferroni"
    result["test"] = "Two-sided paired Wilcoxon signed-rank"
    return result
