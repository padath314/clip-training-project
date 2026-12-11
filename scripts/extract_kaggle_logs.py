"""Write logs for Nivriti's three AdamW baseline runs from her Kaggle notebooks.

Run from the repository root:
    python scripts/extract_kaggle_logs.py

The runs were trained on Kaggle (Tesla T4), so their logs exist only as cell
outputs in notebooks/kaggle_*_adamw.ipynb. This writes them to the same paths
the other runs use, so summarize_results.py and the plot scripts can read them:

    results/<run>_eval_ep30.log      epoch-30 MSCOCO and ImageNet scores
    results/train_logs/<run>.log     full output, one "Averaged stats" line per epoch
"""
import json
from pathlib import Path

RUNS = {"clip": "clip_adamw_lr2e-4_e30",
        "sogclr": "sogclr_adamw_lr2e-4_e30",
        "isogclr": "isogclr_new_adamw_lr2e-4_e30"}

for key, run in RUNS.items():
    nb_path = f"notebooks/kaggle_{key}_adamw.ipynb"
    nb = json.load(open(nb_path))
    out = "".join(
        "".join(o["text"]) if isinstance(o.get("text"), list) else o.get("text", "")
        for cell in nb["cells"] for o in cell.get("outputs", []))
    if out.count("Averaged stats:") != 30:
        raise SystemExit(f"{nb_path}: expected 30 epochs of training output")
    header = (f"# Nivriti Sabhnani's AdamW run, Kaggle Tesla T4.\n"
              f"# Extracted from the cell outputs of {nb_path}.\n")
    Path(f"results/train_logs/{run}.log").write_text(header + out)
    keep = [l for l in out.splitlines()
            if (l.startswith("load checkpoint") and "checkpoint_30" in l)
            or l.startswith(("coco val: {", "zeroshot: {"))]
    Path(f"results/{run}_eval_ep30.log").write_text(header + "\n".join(keep) + "\n")
    print("wrote", run)
