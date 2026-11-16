"""Draw F1 and EM bar graphs from saved results. No API calls are made."""

import json
import math
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")  # Save images without opening a window.
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("Install the plotting package: python -m pip install matplotlib")

ROOT = Path(__file__).resolve().parent
PROMPTS = ("minV1", "midV1", "longV1")

# Replace a directory name here when you want to plot a different experiment.
RUNS = {
    "Mistral Small / Direct": {
        "minV1": "mistral_minV1_hard200_run1",
        "midV1": "mistral_midV1_hard200_run1",
        "longV1": "mistral_longV1_hard200_run1",
    },
    "Mistral Small / Reasoning": {
        "minV1": "mistral_reasoning_minV1_hard200_run1",
        "midV1": "mistral_reasoning_midV1_hard200_run1",
        "longV1": "mistral_reasoning_longV1_hard200_run1",
    },
    "Ministral 14B / Direct": {
        "minV1": "ministral_14b_minV1_hard200_run1",
        "midV1": "ministral_14b_midV1_hard200_run1",
        "longV1": "ministral_14b_longV1_hard200_run1",
    },
}
COLORS = ("#59758E", "#087F72", "#BC8640")


def load_run(run_id, group, prompt):
    folder = ROOT / "results" / run_id
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        records = json.loads((folder / "records.json").read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"Missing file for {run_id}. Check RUNS at the top of this script.") from error
    if not isinstance(records, dict) or not records:
        raise ValueError(f"{run_id} has no saved answers to plot.")
    if len(set(config["question_ids"])) != len(config["question_ids"]):
        raise ValueError(f"{run_id} contains duplicate planned question IDs.")
    if not set(records).issubset(config["question_ids"]):
        raise ValueError(f"{run_id} contains question IDs outside its configuration.")

    expected_method = "direct"
    actual_prompt = config["prompt_version"]
    if group == "Mistral Small / Reasoning":
        expected_method = "structured_reasoning"
        actual_prompt = Path(config["prompt_source"]).stem.replace("reasoning_", "")
    model_prefix = "mistral-small-"
    if group == "Ministral 14B / Direct":
        model_prefix = "ministral-14b-"
    if (config["method"] != expected_method or actual_prompt != prompt
            or not config["model"].startswith(model_prefix)):
        raise ValueError(f"{run_id} does not match its model, method, or prompt label in RUNS.")
    for record in records.values():
        for metric in ("f1", "em"):
            value = record[metric]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {metric} score in {run_id}.")
    return {"name": run_id, "config": config, "records": records}


def average_scores(records, question_ids):
    if not question_ids:
        raise ValueError("No completed questions are available for this comparison.")
    total_f1 = 0
    total_em = 0
    for qid in question_ids:
        total_f1 += records[qid]["f1"]
        total_em += records[qid]["em"]
    count = len(question_ids)
    return 100 * total_f1 / count, 100 * total_em / count


def plot_reasoning_comparison(results, output):
    direct_scores = []
    reasoning_scores = []
    labels = []
    direct_caps = set()
    reasoning_caps = set()
    for prompt in PROMPTS:
        direct = results["Mistral Small / Direct"][prompt]
        reasoning = results["Mistral Small / Reasoning"][prompt]
        for key in ("model", "dataset_sha256"):
            if not direct["config"].get(key) or direct["config"][key] != reasoning["config"].get(key):
                raise ValueError(f"{prompt}: Direct and Reasoning must use the same {key}.")
        common = []
        for qid in direct["config"]["question_ids"]:
            if qid in direct["records"] and qid in reasoning["records"]:
                for key in ("question", "gold"):
                    if direct["records"][qid][key] != reasoning["records"][qid][key]:
                        raise ValueError(f"{prompt}: {key} differs for question {qid}.")
                common.append(qid)
        direct_scores.append(average_scores(direct["records"], common))
        reasoning_scores.append(average_scores(reasoning["records"], common))
        labels.append(f"{prompt}\nn = {len(common)}")
        direct_caps.add(direct["config"]["max_tokens"])
        reasoning_caps.add(reasoning["config"]["max_tokens"])
        print(f"{prompt}: comparing {len(common)} shared questions")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    positions = list(range(len(PROMPTS)))
    for metric, title in enumerate(("Answer F1 (%)", "Exact match (%)")):
        ax = axes[metric]
        direct_values = [scores[metric] for scores in direct_scores]
        reasoning_values = [scores[metric] for scores in reasoning_scores]
        left = ax.bar([x - 0.18 for x in positions], direct_values, width=0.34,
                      color=COLORS[0], label="Direct answers")
        right = ax.bar([x + 0.18 for x in positions], reasoning_values, width=0.34,
                       color=COLORS[1], label="Prompted reasoning")
        ax.bar_label(left, fmt="%.2f", padding=3, fontsize=9)
        ax.bar_label(right, fmt="%.2f", padding=3, fontsize=9)
        ax.set_xticks(positions, labels)
        ax.set_ylim(0, max(direct_values + reasoning_values) + 12)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Mistral Small: direct answers vs prompted reasoning", fontsize=15, fontweight="bold")
    caps = f"Output token caps: Direct {sorted(direct_caps)}; Reasoning {sorted(reasoning_caps)}."
    fig.text(0.5, 0.075, caps, ha="center", fontsize=9)
    fig.text(0.5, 0.035, "Same questions within each prompt; prompts and API settings differ, so this does not isolate the effect of reasoning.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 0.94))
    path = output / "reasoning_comparison.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_all_results(results, output):
    labels, scores, colors = [], [], []
    for index, (group, runs) in enumerate(results.items()):
        for prompt in PROMPTS:
            run = runs[prompt]
            count = len(run["records"])
            planned = len(run["config"]["question_ids"])
            status = " PARTIAL" if count < planned else ""
            labels.append(f"{group} | {prompt}\n{count}/{planned} questions{status}")
            scores.append(average_scores(run["records"], list(run["records"])))
            colors.append(COLORS[index])
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharey=True)
    positions = list(range(len(labels)))
    for metric, title in enumerate(("Answer F1 (%)", "Exact match (%)")):
        ax = axes[metric]
        values = [score[metric] for score in scores]
        bars = ax.barh(positions, values, color=colors, height=0.66)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set_yticks(positions, labels, fontsize=9)
        ax.set_xlim(0, max(values) + 10)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle("All saved experiments", fontsize=16, fontweight="bold")
    fig.text(0.5, 0.045, "Each bar uses that run's completed questions. Partial runs have different denominators; missing questions are not scored as zero.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.075, 1, 0.95))
    path = output / "all_results.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    results = {}
    datasets = set()
    for group, runs in RUNS.items():
        results[group] = {}
        for prompt in PROMPTS:
            results[group][prompt] = load_run(runs[prompt], group, prompt)
            datasets.add(results[group][prompt]["config"].get("dataset_sha256"))
    if None in datasets or "" in datasets or len(datasets) != 1:
        raise ValueError("Choose runs from the same dataset before comparing them.")
    versions = set()
    for run in results["Mistral Small / Reasoning"].values():
        for record in run["records"].values():
            versions.add(record.get("parser_version"))
    if None in versions or len(versions) != 1:
        raise ValueError("Reasoning runs must be scored with one parser version before comparing them.")
    output = ROOT / "plots"
    output.mkdir(exist_ok=True)
    plot_reasoning_comparison(results, output)
    plot_all_results(results, output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f"Cannot generate plots: {error}")
