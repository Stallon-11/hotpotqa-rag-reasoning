import json
import argparse
import numpy as np
from pathlib import Path
from scripts.evaluation import exact_match_score, f1_score


def run_bootstrap(differences: np.ndarray, n_resamples: int = 10000, seed: int = 2026)-> tuple[float, float, float]:
    # Resample the per-question score differences with replacement
    rng = np.random.default_rng(seed)
    n_questions = len(differences)
    sample_means = []

    for _ in range(n_resamples):
        indices = rng.integers(0, n_questions, size=n_questions)
        sample_means.append(differences[indices].mean())

    # 95% confidence interval from the 2.5th and 97.5th percentiles
    low, high = np.percentile(sample_means, [2.5, 97.5])
    return float(differences.mean()), float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap test for HotpotQA predictions")
    parser.add_argument("pred_a", type=Path, help="First prediction file (baseline)")
    parser.add_argument("pred_b", type=Path, help="Second prediction file (comparison)")
    parser.add_argument(
        "--gold",
        type=Path,
        default=Path("dataset/hotpot_dev_fullwiki_v1.json"),
        help="Path to the gold dev dataset",
    )
    parser.add_argument("--resamples", type=int, default=10000, help="Number of bootstrap samples")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    args = parser.parse_args()

    # Load ground-truth answers and both model prediction files
    with open(args.gold, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    gold_answers = {item["_id"]: item["answer"] for item in gold_data}

    with open(args.pred_a, "r", encoding="utf-8") as f:
        preds_a = json.load(f)["answer"]
    with open(args.pred_b, "r", encoding="utf-8") as f:
        preds_b = json.load(f)["answer"]

    # Calculate per-question EM and F1 differences (in percentage points)
    em_diffs = []
    f1_diffs = []

    for qid, gold_ans in gold_answers.items():
        em_a = float(exact_match_score(preds_a[qid], gold_ans))
        em_b = float(exact_match_score(preds_b[qid], gold_ans))
        em_diffs.append((em_b - em_a) * 100)

        f1_a = f1_score(preds_a[qid], gold_ans)[0]
        f1_b = f1_score(preds_b[qid], gold_ans)[0]
        f1_diffs.append((f1_b - f1_a) * 100)

    em_diffs = np.array(em_diffs)
    f1_diffs = np.array(f1_diffs)

    em_mean, em_low, em_high = run_bootstrap(em_diffs, args.resamples, args.seed)
    f1_mean, f1_low, f1_high = run_bootstrap(f1_diffs, args.resamples, args.seed)

    print(f"Comparing {args.pred_b.name} vs {args.pred_a.name} on {len(gold_answers)} questions:")
    print(f"EM diff: {em_mean:+.2f} (95% CI: [{em_low:.2f}, {em_high:.2f}])")
    print(f"F1 diff: {f1_mean:+.2f} (95% CI: [{f1_low:.2f}, {f1_high:.2f}])")


if __name__ == "__main__":
    main()