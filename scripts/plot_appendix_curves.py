"""Per-epoch training curves for the report appendix.

Run from the repository root:
    python scripts/plot_appendix_curves.py

Reads the "Averaged stats" line that clip.py prints after every epoch in
results/train_logs/*.log and writes six figures to figures/:

    appendix_main_grid.png   training loss, 3 losses x {AdamW, AdamP}
    appendix_gamma.png       gamma schedules and their training loss
    appendix_learnable_tau.png  CLIP with fixed vs learnable temperature
    appendix_dropout.png     caption word dropout
    appendix_eta.png         temperature step size eta (loss and mean tau)
    appendix_sgd_sweep.png   3-epoch SGD sweep vs the AdamW control

Training-loss values are only comparable between runs that use the same loss
function, so each panel compares runs of one loss only.
"""
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt

LOGS = Path("results/train_logs")
OUT = Path("figures")
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.3})
BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7f7f7f"


def stats(name, key):
    """Per-epoch values of `key` (e.g. loss_ita, avg_image_tau) from one log."""
    text = (LOGS / f"{name}.log").read_text()
    lines = [l for l in text.splitlines() if l.startswith("Averaged stats:")]
    return [float(re.search(rf"{key}: ([-0-9.eE+]+)", l).group(1)) for l in lines]


def curves(ax, runs, key="loss_ita", ylabel="Training loss"):
    for label, name, color, style in runs:
        y = stats(name, key)
        ax.plot(range(1, len(y) + 1), y, color=color, ls=style, lw=1.8, label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8, frameon=False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / name)


# 1. Main grid: AdamW vs AdamP for each loss
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, (title, loss) in zip(axes, [("CLIP", "clip"), ("SogCLR", "sogclr"),
                                    ("iSogCLR", "isogclr_new")]):
    curves(ax, [("AdamW", f"{loss}_adamw_lr2e-4_e30", BLUE, "-"),
                ("AdamP", f"{loss}_adamp_lr2e-4_e30", ORANGE, "--")])
    ax.set_title(title)
save(fig, "appendix_main_grid.png")

# 2. Gamma schedules (iSogCLR + AdamW)
def gamma_schedule(start, end, decay_epochs, shape, epochs=30):
    out = []
    for e in range(epochs):
        p = min(e / max(decay_epochs - 1, 1), 1.0)
        if shape == "cosine":
            p = 0.5 * (1 - math.cos(math.pi * p))
        out.append(start + (end - start) * p)
    return out

gamma_runs = [("Fixed 0.8", "isogclr_new_adamw_lr2e-4_e30", GREY, "-", [0.8] * 30),
              ("Linear 1.0→0.8", "isogclr_new_adamw_lr2e-4_gamma1to0.8_e30", BLUE, "-",
               gamma_schedule(1.0, 0.8, 30, "linear")),
              ("Linear 1.0→0.5", "isogclr_new_adamw_lr2e-4_gamma1to0.5_e30", ORANGE, "--",
               gamma_schedule(1.0, 0.5, 30, "linear")),
              ("Cosine 1.0→0.2 (15 ep.)", "isogclr_new_adamw_lr2e-4_gammacos1to0.2e15_e30", RED, ":",
               gamma_schedule(1.0, 0.2, 15, "cosine"))]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for label, _, color, style, g in gamma_runs:
    axes[0].plot(range(1, 31), g, color=color, ls=style, lw=1.8, label=label)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("γ")
axes[0].set_title("γ schedule")
axes[0].legend(fontsize=8, frameon=False)
curves(axes[1], [r[:4] for r in gamma_runs])
axes[1].set_title("Training loss (iSogCLR + AdamW)")
save(fig, "appendix_gamma.png")

# 3. Learnable temperature (CLIP + AdamW)
tau_runs = [("Fixed τ", "clip_adamw_lr2e-4_e30", GREY, "-"),
            ("Learnable τ", "clip_adamw_lr2e-4_learntemp_e30", BLUE, "--")]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
curves(axes[0], tau_runs)
axes[0].set_title("Training loss (CLIP + AdamW)")
curves(axes[1], tau_runs, key="avg_image_tau", ylabel="Temperature τ")
axes[1].set_title("Temperature")
save(fig, "appendix_learnable_tau.png")

# 4. Caption word dropout (iSogCLR + AdamW)
fig, ax = plt.subplots(figsize=(5.5, 3.4))
curves(ax, [("Fixed γ", "isogclr_new_adamw_lr2e-4_e30", GREY, "-"),
            ("Fixed γ + dropout", "isogclr_new_adamw_lr2e-4_drop0.2_e30", GREY, "--"),
            ("Annealed γ", "isogclr_new_adamw_lr2e-4_gamma1to0.8_e30", BLUE, "-"),
            ("Annealed γ + dropout", "isogclr_new_adamw_lr2e-4_gamma1to0.8_drop0.2_e30", BLUE, "--")])
ax.set_title("Caption word dropout 20% (iSogCLR + AdamW)")
save(fig, "appendix_dropout.png")

# 5. Temperature step size eta (iSogCLR + AdamW)
eta_runs = [("η=1e-5, fixed γ", "isogclr_new_adamw_lr2e-4_e30", GREY, "-"),
            ("η=1e-5, annealed γ", "isogclr_new_adamw_lr2e-4_gamma1to0.8_e30", GREY, "--"),
            ("η=1e-4, fixed γ", "isogclr_new_adamw_lr2e-4_eta1e-4_e30", GREEN, "-"),
            ("η=1e-4, annealed γ (final)", "isogclr_new_adamw_lr2e-4_gamma1to0.8_eta1e-4_e30", GREEN, "--")]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
curves(axes[0], eta_runs)
axes[0].set_title("Training loss (iSogCLR + AdamW)")
curves(axes[1], eta_runs, key="avg_image_tau", ylabel="Mean image temperature")
axes[1].set_title("Mean per-sample temperature")
save(fig, "appendix_eta.png")

# 6. SGD sweep (3 epochs, 10k pairs, SogCLR)
fig, ax = plt.subplots(figsize=(5.5, 3.4))
sgd = [("AdamW 2e-4 (control)", "sweep_adamw_control", ORANGE, "-")]
for lr, color in [("0.0001", "#c6dbef"), ("0.001", "#9ecae1"), ("0.01", "#6baed6"),
                  ("0.03", "#3182bd"), ("0.1", "#08519c")]:
    sgd.append((f"SGD lr {float(lr):g}", f"sweep_sgd_lr{lr}", color, "--"))
curves(ax, sgd)
ax.set_xticks([1, 2, 3])
ax.set_title("SGD sweep: training loss falls, but scores stay at chance")
save(fig, "appendix_sgd_sweep.png")