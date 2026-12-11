"""Plot the training curve of the iSogCLR baseline against our final model.

Run from the repository root:
    python scripts/plot_report_curves.py

Reads results/train_logs/ and writes figures/train_curves.png. The baseline is
Nivriti's iSogCLR + AdamW run (Kaggle T4).
"""
import re

import matplotlib.pyplot as plt

RUNS = {
    "iSogCLR baseline (fixed γ, η = 1e-5)": "isogclr_new_adamw_lr2e-4_e30",
    "Final: annealed γ + η = 1e-4": "isogclr_new_adamw_lr2e-4_gamma1to0.8_eta1e-4_e30",
}
COLORS = ["#7f8c8d", "#e67e22"]


def train_loss(run):
    text = open(f"results/train_logs/{run}.log").read()
    return [float(v) for v in re.findall(r"Averaged stats:.*?loss_ita: ([0-9.eE+-]+)", text)]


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
fig.savefig("figures/train_curves.png", dpi=300)
print("saved figures/train_curves.png")
