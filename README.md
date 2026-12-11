# Comparing Contrastive Losses and Optimizers for CLIP Training

CSCE 633 (Fall 2026) course project: *Improving CLIP Training*.
Team: Nivriti Sabhnani and Susan Varghese Padath.

We compare three contrastive losses (CLIP, SogCLR, iSogCLR) with two optimizers
(AdamW, AdamP), then try several changes to iSogCLR. Our best model scores
**18.17%** on the course metric (validation).

Fixed by the project: 100k-pair CC3M subset for training, pretrained ResNet-50
(timm) and DistilBERT (Hugging Face), batch size 128, 30 epochs. The score is
the average of MSCOCO image-to-text Recall@1, text-to-image Recall@1, and
ImageNet zero-shot top-1 accuracy.

## Final model

iSogCLR + AdamW, with γ annealed linearly from 1.0 to 0.8 and the temperature
step size η raised from 1e-5 to 1e-4.

| I→T R@1 | T→I R@1 | ImageNet top-1 | Average |
|---|---|---|---|
| 14.78 | 11.16 | 28.58 | **18.17** |

**Download the trained checkpoint** (about 350 MB) from the [v1.0-final GitHub release](https://github.com/padath314/clip-training-project/releases/tag/v1.0-final) (public), or from [Google Drive](https://drive.google.com/drive/folders/1Y95QcOds-_GEgMO7-UiuG9s8uXOzzE9s). Use `final_18.17_isogclr_gamma1to0.8_eta1e-4.pth`; the 17.42% file is the earlier model shown in our presentation. The folder is shared with university accounts, so open it while signed in
with your institute email.

SHA-256 of the final checkpoint: `feab3c55facec28724f0a33d2a8d7cae09c177d6ead5b4f3400c604d10f24237`. The same file was submitted on Canvas.

To train it from scratch instead:

```bash
ISOGCLR_GAMMA_START=1.0 ISOGCLR_GAMMA_END=0.8 ISOGCLR_ETA=1e-4 \
  ./run.sh isogclr_new adamw 2e-4 gamma1to0.8_eta1e-4
```

and evaluate any checkpoint with:

```bash
./scripts/evaluate.sh path/to/checkpoint_30.pth isogclr_new
```

### Evaluating our model (for graders)

1. Download `final_18.17_isogclr_gamma1to0.8_eta1e-4.pth` (link above) and check
   `shasum -a 256` matches the hash above.
2. Follow **Setup** below (environment, data, `source env.sh`).
3. Run `./scripts/evaluate.sh final_18.17_isogclr_gamma1to0.8_eta1e-4.pth isogclr_new`.

On the provided validation sets this prints I→T R@1 14.78, T→I R@1 11.16 and
ImageNet top-1 28.58 (average 18.17). Scores near zero mean the checkpoint did
not load: `clip.py` loads weights with `strict=False`, so a wrong file fails
silently.

The model uses the course code's default architecture (ResNet-50 + DistilBERT,
`--embed_dim 256`, `--image_res 256`), and our changes only affect training, so
the checkpoint also loads in the unmodified course code with
`--evaluate --checkpoint <file>`. To evaluate on other data, change
`args.val_coco_file` / `args.coco_image_root` (set near the end of
`iSogCLR/bimodal_exps/clip.py`) and `--zs_datafolder`.

## Setup

1. Clone this repository and install the course requirements
   (`iSogCLR/requirements.txt`) in a Python 3.10 or 3.11 environment with a CUDA GPU.
   Each 30-epoch run takes about 2 hours and 9 GB of GPU memory on an RTX 4070.
2. Download the course data from the
   [project Drive folder](https://drive.google.com/drive/folders/1Wh-X0YHUoJCRdIS2hVFtRC6xU5JToqvz)
   and extract it into the repository root:
   ```
   clip_train/                 cc3m_train_subset.json, coco_val.json
   datasets/cc3m_subset_100k/  training images
   datasets/mscoco_val/        retrieval validation
   datasets/imagenet/val/      zero-shot validation
   ```
3. Run `source env.sh` in every new shell. It sets `PYTHONPATH` and the
   Hugging Face cache.

## Running experiments

`run.sh` trains for 30 epochs, evaluates the epoch-30 checkpoint, copies the
arguments and evaluation log to `results/`, and keeps only every fifth checkpoint:

```bash
./run.sh <loss> <optimizer> [lr] [tag] [extra clip.py flags]
```

`loss` is `clip`, `sogclr` or `isogclr_new`. `optimizer` is `adamw` or `adamp`.
Shared settings: learning rate 2e-4, weight decay 0.02, cosine schedule with
5 warmup epochs, τ = 0.01, γ = 0.8, mixed precision, seed 42.

| Experiment | Command |
|---|---|
| Main grid (6 runs) | `./run.sh {clip,sogclr,isogclr_new} {adamw,adamp}` |
| Learnable τ for CLIP | `./run.sh clip adamw 2e-4 learntemp --learnable_temp` |
| γ annealed 1.0 → 0.8 | `ISOGCLR_GAMMA_START=1.0 ISOGCLR_GAMMA_END=0.8 ./run.sh isogclr_new adamw 2e-4 gamma1to0.8` |
| γ annealed 1.0 → 0.5 | `ISOGCLR_GAMMA_START=1.0 ISOGCLR_GAMMA_END=0.5 ./run.sh isogclr_new adamw 2e-4 gamma1to0.5` |
| Cosine γ 1.0 → 0.2 by epoch 15 | `ISOGCLR_GAMMA_START=1.0 ISOGCLR_GAMMA_END=0.2 ISOGCLR_GAMMA_EPOCHS=15 ISOGCLR_GAMMA_SHAPE=cosine ./run.sh isogclr_new adamw 2e-4 gammacos1to0.2e15` |
| Caption word dropout 20% | `CAPTION_DROPOUT=0.2 ./run.sh isogclr_new adamw 2e-4 drop0.2` |
| Temperature step η = 1e-4 | `ISOGCLR_ETA=1e-4 ./run.sh isogclr_new adamw 2e-4 eta1e-4` |
| iSogCLR penalty ρ = 4 | `ISOGCLR_GAMMA_START=1.0 ISOGCLR_GAMMA_END=0.8 ./run.sh isogclr_new adamw 2e-4 gamma1to0.8_rho4 --rho_I 4 --rho_T 4` |

To combine changes, set several variables at once (as in the final-model command).
For the AdamP γ run, swap `adamw` for `adamp`.

## Our changes to the course code

All changes are marked `[team change]` in the source and are off by default,
so the original behaviour is unchanged unless a variable is set.

| File | Change | Controlled by |
|---|---|---|
| `models/losses.py` | Temperature step size η for iSogCLR, which the course code hard-coded to 1e-5 (the `--eta_init` flag does not reach this class) | `ISOGCLR_ETA` |
| `models/losses.py` | Linear or cosine schedule for γ | `ISOGCLR_GAMMA_START`, `ISOGCLR_GAMMA_END`, `ISOGCLR_GAMMA_EPOCHS`, `ISOGCLR_GAMMA_SHAPE` |
| `dataset/caption_dataset.py` | Random word dropout on training captions only | `CAPTION_DROPOUT` |
| `clip.py` | Added the missing `--momentum` flag, needed by `--opt momentum` | `--momentum` (default 0.9) |

Paths are relative to `iSogCLR/bimodal_exps/`.

## Results

All 30-epoch validation results, from `results/*_eval_ep30.log`. Reproduce the
table with `python scripts/summarize_results.py`.

The three plain AdamW baselines (CLIP, SogCLR, iSogCLR + AdamW) are Nivriti's
runs on a Kaggle Tesla T4; their logs in `results/` are extracted from
`notebooks/kaggle_*_adamw.ipynb`. All other runs used an RTX 4070, so the later
experiments differ from their AdamW baseline in hardware as well as in the
setting being tested.

| Run | I→T R@1 | T→I R@1 | ImageNet | Avg |
|---|---|---|---|---|
| iSogCLR + AdamW, γ 1.0→0.8, η 1e-4 (**final**) | 14.78 | 11.16 | 28.58 | **18.17** |
| iSogCLR + AdamW, η 1e-4 | 14.90 | 10.94 | 27.47 | 17.77 |
| iSogCLR + AdamW, γ 1.0→0.8, ρ 4 | 14.20 | 10.88 | 27.72 | 17.60 |
| iSogCLR + AdamW, γ 1.0→0.8 | 14.14 | 10.74 | 27.38 | 17.42 |
| iSogCLR + AdamP, γ 1.0→0.8 | 14.00 | 10.85 | 27.15 | 17.33 |
| iSogCLR + AdamW | 14.40 | 10.65 | 26.35 | 17.13 |
| iSogCLR + AdamP | 14.10 | 10.77 | 26.17 | 17.01 |
| iSogCLR + AdamW, γ 1.0→0.5 | 13.58 | 10.59 | 26.85 | 17.01 |
| iSogCLR + AdamW, γ 1.0→0.8, dropout 0.2 | 14.30 | 10.30 | 26.35 | 16.98 |
| iSogCLR + AdamW, cosine γ 1.0→0.2 | 15.04 | 10.63 | 24.72 | 16.80 |
| iSogCLR + AdamW, dropout 0.2 | 13.82 | 10.46 | 25.41 | 16.57 |
| iSogCLR + AdamW, γ 1.0→0.8, lr 3e-4 | 13.12 | 10.03 | 25.90 | 16.35 |
| SogCLR + AdamP | 13.70 | 10.42 | 24.41 | 16.18 |
| SogCLR + AdamW | 13.34 | 10.42 | 24.68 | 16.15 |
| CLIP + AdamW, learnable τ | 12.56 | 9.33 | 22.81 | 14.90 |
| CLIP + AdamW | 12.44 | 9.39 | 21.76 | 14.53 |
| CLIP + AdamP | 12.28 | 9.14 | 21.19 | 14.20 |

Each setting was run once (seed 42).

## Repository layout

```
run.sh, env.sh            train + evaluate one configuration; shell setup
iSogCLR/                  course code (branch `project` of xywei00/csce689_iSogCLR) with our changes
scripts/
  evaluate.sh             evaluate a checkpoint on MSCOCO + ImageNet
  summarize_results.py    print the results table from results/
  extract_kaggle_logs.py  write logs for Nivriti's AdamW baselines from her notebooks
  plot_report_curves.py   training curve of the iSogCLR baseline vs the final model
  plot_gamma_gain.py      figure of the gain from annealing gamma
  plot_optimizer_comparison.py  figure comparing AdamW and AdamP
  make_smoke.py           build a small subset for quick pipeline tests
  optimizer_screening.py  3-epoch optimizer screen (AdamP, AdamW, Lion, Adam, RMSprop)
figures/                  figures made by the plot scripts
notebooks/
  kaggle_*_adamw.ipynb    Nivriti's AdamW baseline runs on Kaggle (one per loss)
  faster_hprc_setup.ipynb setup notebook for TAMU FASTER
  course_starter_sogclr.ipynb  the course's starter notebook
results/
  *_args.json, *_eval_ep30.log  arguments and epoch-30 scores for every run
                          (no args.json for the three Kaggle AdamW baselines)
  train_logs/             full training logs, the SGD sweep, and smoke tests
  val_curves/             scores at epochs 5–25 for the final model
  screening/              3-epoch optimizer screening (AdamP, AdamW, Lion, Adam, RMSprop)
docs/experiment_log.md    dated log of what we ran and why
```

## Notes

- **SGD with momentum** stayed at chance level in a 3-epoch sweep (learning
  rates 1e-4 to 0.1, weight decay 0.02 and 5e-4, SogCLR and CLIP losses), so we
  replaced it with AdamP. Logs: `results/train_logs/sweep_*`.
- **Learnable τ with SogCLR** had no effect: τ stayed at 0.01 throughout.
- If `ISOGCLR_GAMMA_START` is set, also set `ISOGCLR_GAMMA_END`.