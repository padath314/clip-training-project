from pathlib import Path
import os, sys, json, subprocess, time, re, shlex, math
import torch
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent  # repository root
DATA = REPO / 'datasets'
OUTPUT = REPO / 'results' / 'screening'
OUTPUT.mkdir(parents=True, exist_ok=True)
assert torch.cuda.is_available(), 'Run with the CUDA-enabled CPython interpreter.'
print(sys.executable, torch.__version__, torch.cuda.get_device_name(0))
print('VRAM GiB:', torch.cuda.get_device_properties(0).total_memory / 2**30)

def unique_file(name):
    paths = [p for p in REPO.rglob(name) if OUTPUT not in p.parents and '.git' not in p.parts]
    if len(paths) != 1:
        raise RuntimeError(f'Set path manually for {name}: {paths}')
    return paths[0]

SCRIPT = REPO / 'bimodal_exps/clip.py'
if not SCRIPT.is_file():
    SCRIPT = unique_file('clip.py')
ANN = unique_file('cc3m_10k.json').parent
assert (ANN / 'coco_val.json').is_file()
assert (DATA / 'cc3m_subset_100k').is_dir()
IMAGENET = DATA / 'imagenet' / 'val'
if not IMAGENET.is_dir():
    IMAGENET = DATA / 'imagenet'
classes = [p for p in IMAGENET.iterdir() if p.is_dir() and re.fullmatch(r'n[0-9]{8}', p.name)]
assert len(classes) == 1000, f'Set IMAGENET to the directory containing 1000 class folders: {IMAGENET}'
train = json.loads((ANN / 'cc3m_10k.json').read_text())
assert len(train) == 10000, len(train)
print('Script:', SCRIPT, 'Annotations:', ANN, 'ImageNet:', IMAGENET, sep='\n')
print('Training records:', len(train))
print('COCO annotation records:', len(json.loads((ANN / 'coco_val.json').read_text())))

OPTIMIZERS = ['adam', 'adamw', 'adamp', 'lion', 'rmsprop']
EPOCHS = 3
BATCH = 128
LR = 2e-4
WD = 0.02
SEED = 42
WARMUP = 0
SCHEDULE = 'cosine'

# Inspect the actual CLI before spending GPU time.
env = dict(os.environ, OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1')
help_run = subprocess.run([sys.executable, str(SCRIPT), '--help'], cwd=REPO, env=env, capture_output=True, text=True)
if help_run.returncode:
    raise RuntimeError(help_run.stdout + help_run.stderr)
help_text = help_run.stdout
print(help_text)


# Use the repository's optimizer factory (typically timm). Record the actual
# optimizer class when constructed, without changing the optimizer implementation.
WRAPPER = OUTPUT / 'verified_train.py'
WRAPPER.write_text(r"""
import sys, runpy, torch, atexit
from pathlib import Path
script = Path(sys.argv.pop(1)).resolve()
sys.path.insert(0, str(script.parent))
sys.path.insert(0, str(script.parent.parent))
original_init = torch.optim.Optimizer.__init__
def audited_init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    print('ACTUAL_OPTIMIZER=' + type(self).__name__, flush=True)
torch.optim.Optimizer.__init__ = audited_init
@atexit.register
def memory():
    if torch.cuda.is_available():
        print('PEAK_GPU_GIB=' + str(torch.cuda.max_memory_allocated()/2**30), flush=True)
sys.argv[0] = str(script)
runpy.run_path(str(script), run_name='__main__')
""")
BASE = [sys.executable, '-u', str(WRAPPER), str(SCRIPT),
    '--data_path', str(DATA), '--ann_path', str(ANN),
    '--train_file', 'cc3m_10k.json', '--train_image_root', 'cc3m_subset_100k',
    '--image_encoder', 'resnet50', '--text_encoder', 'distilbert-base-uncased',
    '--init_model', '--use_amp', '--no-distributed',
    '--batch_size_train', str(BATCH), '--batch_size_test', str(BATCH),
    '--epochs', str(EPOCHS), '--seed', str(SEED), '--lr', str(LR),
    '--weight_decay', str(WD), '--sched', SCHEDULE, '--warmup_epochs', str(WARMUP),
    '--temp', '0.01', '--sogclr_gamma', '0.8', '--ita_type', 'sogclr']
# Only use flags present in the existing CLI; fail rather than silently changing settings.
missing = [a for a in BASE if a.startswith('--') and a not in help_text]
assert not missing, f'Unsupported flags: {missing}'
print(shlex.join(BASE))


def run_command(args, log):
    start = time.perf_counter()
    with log.open('w', buffering=1) as f:
        f.write(shlex.join(args) + '\n')
        with subprocess.Popen(args, cwd=REPO, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors='replace') as p:
            for line in p.stdout:
                f.write(line)
                print(line, end='', flush=True)
            rc = p.wait()
    if rc:
        raise RuntimeError(f'Exit {rc}; inspect {log}')
    return time.perf_counter() - start

def last_record(path, keys):
    if path.exists():
        for line in reversed(path.read_text().splitlines()):
            try: row = json.loads(line)
            except ValueError: continue
            if isinstance(row, dict) and set(keys) <= row.keys(): return row
    raise RuntimeError(f'Missing metrics {keys} in {path}')

def run_optimizer(opt):
    folder = OUTPUT / opt
    folder.mkdir(exist_ok=True)
    args = BASE + ['--opt', opt]
    checkpoint = folder / f'checkpoint_{EPOCHS}.pth'
    result = folder / 'result.json'
    config = {'command': args, 'imagenet': str(IMAGENET), 'commit': subprocess.check_output(['git','rev-parse','HEAD'], cwd=REPO,text=True).strip()}
    if result.exists():
        saved = json.loads(result.read_text())
        if saved['config'] == config:
            print('Already complete:', opt)
            return saved
        raise RuntimeError(f'Configuration changed: move old folder {folder} first.')
    seconds = run_command(args + ['--output_dir', str(folder)], folder / 'training.log')
    log = (folder / 'training.log').read_text()
    actual = re.findall(r'ACTUAL_OPTIMIZER=(\w+)', log)
    if not any(x.lower() == opt for x in actual):
        raise RuntimeError(f'Optimizer not verified: requested {opt}, observed {actual}')
    assert checkpoint.is_file(), f'Missing {checkpoint}'
    val = folder / 'validation'
    val.mkdir(exist_ok=True)
    eval_seconds = run_command(args + ['--evaluate', '--checkpoint', str(checkpoint),
        '--zs_dataset', 'imagenet', '--zs_datafolder', str(IMAGENET), '--output_dir', str(val)], folder / 'evaluation.log')
    coco = last_record(val / 'coco_log.txt', ['val_txt_r1','val_img_r1'])
    imagenet = last_record(val / 'zeroshot_imagenet_log.txt', ['zeroshot_top1'])
    scores = [float(coco['val_txt_r1']), float(coco['val_img_r1']), float(imagenet['zeroshot_top1'])]
    assert all(math.isfinite(x) and 0 <= x <= 100 for x in scores)
    mem = re.findall(r'PEAK_GPU_GIB=([\d.]+)', log)
    row = dict(optimizer=opt, image_to_text_r1=scores[0], text_to_image_r1=scores[1], imagenet_top1=scores[2], average=sum(scores)/3, training_seconds=seconds, evaluation_seconds=eval_seconds, peak_gpu_gib=float(mem[-1]) if mem else None, config=config)
    result.write_text(json.dumps(row, indent=2))
    return row


import argparse
parser = argparse.ArgumentParser(description="Five optimizer screening")
parser.add_argument("--optimizers", nargs="+", choices=OPTIMIZERS, default=OPTIMIZERS)
options = parser.parse_args()
failures = {}
for opt in options.optimizers:
    try:
        run_optimizer(opt)
    except Exception as exc:
        failures[opt] = str(exc)
        print(f"FAILED {opt}: {exc}", file=sys.stderr, flush=True)

rows = []
for opt in OPTIMIZERS:
    p = OUTPUT / opt / 'result.json'
    if p.exists():
        row = json.loads(p.read_text()); row.pop('config', None); rows.append(row)
    else: print('Incomplete:', opt)
assert rows, 'No successful runs yet.'
df = pd.DataFrame(rows).sort_values('average', ascending=False)
df.to_csv(OUTPUT / 'optimizer_results.csv', index=False)
print(df.round(4).to_string(index=False))
metrics = ['image_to_text_r1','text_to_image_r1','imagenet_top1','average']
ax = df.set_index('optimizer')[metrics].plot.bar(figsize=(10,5), rot=0)
ax.set_ylabel('Score (%)'); ax.set_title('SogCLR optimizer screening: 10K pairs, 3 epochs')
plt.tight_layout(); plt.savefig(OUTPUT / 'optimizer_scores.png', dpi=200); plt.close()
ax = df.set_index('optimizer')['training_seconds'].plot.bar(figsize=(8,4), rot=0)
ax.set_ylabel('Training command wall time (s)'); plt.tight_layout()
plt.savefig(OUTPUT / 'runtime.png', dpi=200); plt.close()
print('Results:', OUTPUT)
if failures:
    print("Failed runs:", failures, file=sys.stderr)
    sys.exit(1)
