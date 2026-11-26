import json
from pathlib import Path

import matplotlib.pyplot as plt


project = Path(__file__).resolve().parent
results = project / "results"
prompts = ["min", "mid", "long"]


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def mean_f1(records, question_ids):
    scores = [records[qid]["f1"] for qid in question_ids]
    return 100 * sum(scores) / len(scores)


all_f1 = []
all_em = []
direct_f1 = []
reasoning_f1 = []
pair_labels = []

for prompt in prompts:
    run = results / f"mistral_reasoning_{prompt}V1.1_hard200_run1"
    baseline = results / f"mistral_{prompt}V1_hard200_run1"

    # Read the scores for all 200 questions.
    metrics = read_json(run / "metrics.json")
    all_f1.append(100 * metrics["answer_f1"])
    all_em.append(100 * metrics["answer_em"])

    # Some baseline runs stopped early. Compare only the same questions.
    direct = read_json(baseline / "records.json")
    reasoning = read_json(run / "records.json")
    shared_ids = [qid for qid in direct if qid in reasoning]
    direct_f1.append(mean_f1(direct, shared_ids))
    reasoning_f1.append(mean_f1(reasoning, shared_ids))
    pair_labels.append(f"{prompt}\n{len(shared_ids)} questions")


def add_bars(ax, labels, values, offset, color, name):
    positions = [i + offset for i in range(len(labels))]
    bars = ax.bar(positions, values, width=0.36, color=color, label=name)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_xticks(range(len(labels)), labels)


fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
fig.suptitle("HotpotQA V1.1 results", fontsize=18, fontweight="bold")

left.set_title("All 200 questions")
left.set_ylabel("Score (%)")
add_bars(left, prompts, all_f1, -0.2, "#00796B", "Answer F1")
add_bars(left, prompts, all_em, 0.2, "#526F98", "Exact match")

right.set_title("Same questions in both runs")
right.set_ylabel("Answer F1 (%)")
add_bars(right, pair_labels, direct_f1, -0.2, "#526F98", "Direct V1")
add_bars(right, pair_labels, reasoning_f1, 0.2, "#00796B", "Reasoning V1.1")

for ax in (left, right):
    ax.set_ylim(0, 60)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", ncols=2, frameon=False)

output = project / "plots" / "v1_1_results.png"
output.parent.mkdir(exist_ok=True)
fig.savefig(output, dpi=180)
plt.close(fig)
print(f"Saved {output}")
