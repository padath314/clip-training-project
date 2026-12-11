import re, ast
import numpy as np
import matplotlib.pyplot as plt

def score(run):
    t = open(f"results/{run}_eval_ep30.log").read()
    c = ast.literal_eval(re.search(r"coco val: (\{.*?\})", t).group(1))
    z = ast.literal_eval(re.search(r"zeroshot: (\{.*?\})", t).group(1))
    return (c["txt_r1"] + c["img_r1"] + z["zeroshot_top1"]) / 3

losses = ["CLIP", "SogCLR", "iSogCLR"]
names = ["clip", "sogclr", "isogclr_new"]
adamw = [score(f"{n}_adamw_lr2e-4_e30") for n in names]
adamp = [score(f"{n}_adamp_lr2e-4_e30") for n in names]
print("AdamW", np.round(adamw, 2), "AdamP", np.round(adamp, 2))

BG, FG, MUTE = "#0f1729", "#e2e8f0", "#94a3b8"
TEAL, AMBER = "#3ccfbf", "#f4be5e"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG, "axes.edgecolor": MUTE,
    "xtick.color": FG, "ytick.color": MUTE, "font.size": 20,
    "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(figsize=(12, 5.6))
x = np.arange(3)
w = 0.36
for vals, off, col, lab in [(adamw, -w/2, TEAL, "AdamW"), (adamp, w/2, AMBER, "AdamP")]:
    bars = ax.bar(x + off, vals, w, color=col, label=lab)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.3, f"{b.get_height():.2f}",
                ha="center", va="bottom", fontsize=18)
ax.set_xticks(x, losses)
ax.set_ylabel("Average validation score (%)")
ax.set_ylim(0, 20.5)
ax.legend(loc="upper left", frameon=False, ncol=2)
fig.savefig("figures/optimizer_comparison.png", dpi=300, bbox_inches="tight")
print("saved figures/optimizer_comparison.png")
