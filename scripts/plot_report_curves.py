"""Plot validation and training curves for the report.

Run from the repository root:
    python scripts/plot_report_curves.py

Reads results/val_curves/ (epochs 5-25), results/*_eval_ep30.log (epoch 30)
and results/train_logs/, and writes val_curves.png and train_curves.png.
Compares the iSogCLR baseline with our final model.
"""
import ast
import re

import matplotlib.pyplot as plt

RUNS = {
    "iSogCLR baseline (fixed γ, η = 1e-5)": "isogclr_new_adamw_lr2e-4_e30",
    "Final: annealed γ + η = 1e-4": "isogclr_new_adamw_lr2e-4_gamma1to0.8_eta1e-4_e30",
}
COLORS = ["#7f8c8d", "#e67e22"]
EPOCHS = [5, 10, 15, 20, 25, 30]


def scores(path):
    text = open(path).read()
    coco = ast.literal_eval(re.search(r"coco val: (\{.*?\})", text).group(1))
    zs = ast.literal_eval(re.search(r"zeroshot: (\{.*?\})", text).group(1))
    return coco["txt_r1"], coco["img_r1"], zs["zeroshot_top1"]


def val_curve(run):
    rows = []
    for ep in EPOCHS:
        if ep == 30:
            path = f"results/{run}_eval_ep30.log"
        else:
            path = f"results/val_curves/{run}_ep{ep}.log"
        rows.append(scores(path))
    return rows


def train_loss(run):
    text = open(f"results/train_logs/{run}.log").read()
    return [float(v) for v in re.findall(r"Averaged stats:.*?loss_ita: ([0-9.eE+-]+)", text)]


fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
titles = ["Average", "Image→Text R@1", "Text→Image R@1", "ImageNet top-1"]
for (label, run), color in zip(RUNS.items(), COLORS):
    rows = val_curve(run)
    avg = [sum(r) / 3 for r in rows]
    series = [avg, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]]
    print(label, [round(a, 2) for a in avg])
    for ax, values in zip(axes, series):
        ax.plot(EPOCHS, values, marker="o", color=color, lw=2, label=label)
for ax, title in zip(axes, titles):
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_xticks(EPOCHS)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Validation score (%)")
axes[0].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig("val_curves.png", dpi=300)
print("saved val_curves.png")

fig, ax = plt.subplots(figsize=(6, 4))
for (label, run), color in zip(RUNS.items(), COLORS):
    loss = train_loss(run)
    ax.plot(range(1, len(loss) + 1), loss, color=color, lw=2, label=label)
ax.set_xlabel("Epoch")
ax.set_ylabel("Training objective")
ax.set_title("iSogCLR training objective")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("train_curves.png", dpi=300)
print("saved train_curves.png")