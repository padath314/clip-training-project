"""Print a results table from the epoch-30 evaluation logs.

Run from the repository root:
    python scripts/summarize_results.py
"""
import ast
import glob
import re

rows = []
for path in sorted(glob.glob("results/*_eval_ep30.log")):
    text = open(path).read()
    coco = ast.literal_eval(re.search(r"coco val: (\{.*?\})", text).group(1))
    zs = ast.literal_eval(re.search(r"zeroshot: (\{.*?\})", text).group(1))
    i2t, t2i, top1 = coco["txt_r1"], coco["img_r1"], zs["zeroshot_top1"]
    name = path.split("/")[-1].replace("_eval_ep30.log", "")
    rows.append((name, i2t, t2i, top1, (i2t + t2i + top1) / 3))

print(f"{'run':52s} {'I2T@1':>6} {'T2I@1':>6} {'IN@1':>6} {'Avg':>6}")
for name, i2t, t2i, top1, avg in sorted(rows, key=lambda r: -r[4]):
    print(f"{name:52s} {i2t:6.2f} {t2i:6.2f} {top1:6.2f} {avg:6.2f}")
