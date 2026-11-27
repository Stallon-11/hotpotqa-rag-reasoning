"""Compare Baseline V1.1 and Reasoning V1.1 on the same HotpotQA questions."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


project = Path(__file__).resolve().parent
results = project / "results"
prompts = ["min", "mid", "long"]


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def average(records, ids, metric):
    return 100 * sum(records[qid][metric] for qid in ids) / len(ids)


baseline_f1, reasoning_f1 = [], []
baseline_em, reasoning_em = [], []
labels = []

for prompt in prompts:
    baseline_dir = results / f"mistral_{prompt}V1.1_hard200_run1"
    reasoning_dir = results / f"mistral_reasoning_{prompt}V1.1_hard200_run1"
    baseline = read_json(baseline_dir / "records.json")
    reasoning = read_json(reasoning_dir / "records.json")

    # Some baseline runs stopped early. Use the same questions for both scores.
    shared = [qid for qid in baseline if qid in reasoning]
    if not shared:
        raise ValueError(f"No shared questions for {prompt}")
    for qid in shared:
        for key in ("question", "gold"):
            if baseline[qid][key] != reasoning[qid][key]:
                raise ValueError(f"Different {key} for {qid}")

    baseline_f1.append(average(baseline, shared, "f1"))
    reasoning_f1.append(average(reasoning, shared, "f1"))
    baseline_em.append(average(baseline, shared, "em"))
    reasoning_em.append(average(reasoning, shared, "em"))
    labels.append(f"{prompt}\n{len(shared)} questions")


def plot_scores(ax, title, baseline_scores, reasoning_scores):
    x = range(len(labels))
    left = ax.bar([i - 0.2 for i in x], baseline_scores, width=0.38,
                  color="#526F98", label="Baseline V1.1")
    right = ax.bar([i + 0.2 for i in x], reasoning_scores, width=0.38,
                   color="#00796B", label="Reasoning V1.1")
    ax.bar_label(left, fmt="%.2f", padding=3, fontsize=9)
    ax.bar_label(right, fmt="%.2f", padding=3, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_title(title)
    ax.set_ylabel("Score (%)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)


fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
fig.suptitle("HotpotQA V1.1: Baseline vs. Reasoning", fontsize=17, fontweight="bold")
plot_scores(left, "Answer F1", baseline_f1, reasoning_f1)
plot_scores(right, "Exact match", baseline_em, reasoning_em)
left.set_ylim(0, max(baseline_f1 + reasoning_f1 + baseline_em + reasoning_em) + 8)
fig.legend(*left.get_legend_handles_labels(), loc="upper center",
           bbox_to_anchor=(0.5, 0.91), ncols=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.85))

output = project / "plots" / "v1_1_results.png"
output.parent.mkdir(exist_ok=True)
fig.savefig(output, dpi=180)
plt.close(fig)
print(f"Saved {output}")
