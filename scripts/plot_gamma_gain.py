import re, ast
import numpy as np
import matplotlib.pyplot as plt

def metrics(run):
    t = open(f"results/{run}_eval_ep30.log").read()
    c = ast.literal_eval(re.search(r"coco val: (\{.*?\})", t).group(1))
    z = ast.literal_eval(re.search(r"zeroshot: (\{.*?\})", t).group(1))
    m = [c["txt_r1"], c["img_r1"], z["zeroshot_top1"]]
    return np.array(m + [sum(m) / 3])

gw = metrics("isogclr_new_adamw_lr2e-4_gamma1to0.8_e30") - metrics("isogclr_new_adamw_lr2e-4_e30")
gp = metrics("isogclr_new_adamp_lr2e-4_gamma1to0.8_e30") - metrics("isogclr_new_adamp_lr2e-4_e30")
print("AdamW gain", np.round(gw, 2), "AdamP gain", np.round(gp, 2))

BG, FG, MUTE = "#0f1729", "#e2e8f0", "#94a3b8"
TEAL, AMBER = "#3ccfbf", "#f4be5e"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG, "axes.edgecolor": MUTE,
    "xtick.color": FG, "ytick.color": MUTE, "font.size": 20,
    "axes.spines.top": False, "axes.spines.right": False})

labels = ["Image→Text\nR@1", "Text→Image\nR@1", "ImageNet\ntop-1", "Average"]
fig, ax = plt.subplots(figsize=(12, 5.6))
x = np.arange(4)
w = 0.36
for vals, off, col, lab in [(gw, -w/2, TEAL, "AdamW"), (gp, w/2, AMBER, "AdamP")]:
    bars = ax.bar(x + off, vals, w, color=col, label=lab)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + (0.04 if h >= 0 else -0.04), f"{h:+.2f}",
                ha="center", va="bottom" if h >= 0 else "top", fontsize=18)
ax.axhline(0, color=MUTE, lw=1.5)
ax.set_xticks(x, labels)
ax.set_ylabel("Gain from annealed γ (points)")
ax.set_ylim(-0.35, 1.25)
ax.legend(loc="upper left", frameon=False, ncol=2)
fig.savefig("figures/gamma_gain.png", dpi=300, bbox_inches="tight")
print("saved figures/gamma_gain.png")
