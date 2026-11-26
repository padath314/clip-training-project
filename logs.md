### Susan 11th November 2026
Dataset is here --> https://drive.google.com/drive/folders/1Wh-X0YHUoJCRdIS2hVFtRC6xU5JToqvz
Source Colab Notebook --> https://colab.research.google.com/drive/1FTF-cTcW11Gyrwu8uhTZOXgLsjp49Z9W?usp=sharing

**Done**
- Set up project repo `clip-training-project` locally with a Python venv (`.venv`)
- Downloaded and extracted all datasets:
  - `clip_train/`: cc3m_train_subset.json, coco_val.json, readme.md
  - `datasets/cc3m_subset_100k/cc_data/`: training images (100k)
  - `datasets/mscoco_val/`: retrieval validation
  - `datasets/imagenet/val/`: zero-shot validation (1000 classes)
- ImageNet val mirror (own Drive copy) ID: `1ZdThAM7B3w1KKDkQNPFXZLeiMICjotwr`
- Added `.gitignore` (data, venv, checkpoints, outputs)

**To fix next time**
- Mac has no NVIDIA GPU / CUDA: training must run on a GPU platform (HPRC / Kaggle / Colab Pro, TBD)
- venv is Python 3.14; recreate with 3.10/3.11 for PyTorch + requirements
- Set `PYTHONPATH` and `HUGGINGFACE_HUB_CACHE` in the shell (the notebook's `!export` doesn't persist)

**Reference benchmarks (bs 128, 30 epochs), our sanity target**
| Method | TR@1 | IR@1 | ImageNet ACC@1 | Avg |
|---|---|---|---|---|
| CLIP | 12.0 | 9.32 | 21.35 | 14.22 |
| SogCLR | 14.38 | 10.73 | 24.54 | 16.55 |

**Next**
- [ ] Verify cc3m JSON image paths match `cc_data/` layout
- [ ] Clone training code (`csce689_iSogCLR`, branch `project`)
- [ ] Pick GPU platform and set up env + data there
- [ ] Smoke test (2k subset, 1 epoch) + COCO and ImageNet eval
- [ ] Launch CLIP + AdamW baseline (30 epochs), then SogCLR + AdamW (gamma 0.8, tau 0.01)
- [ ] Thu sync with B: loss curves, time/epoch, val numbers

### Susan 17th November 2026
- Cloned iSogCLR code; verified data paths match. Losses: clip / sogclr / isogclr_new (+ cyclip, vicreg, onlineclr available). Optimizers: adamw (default), radam/nadam, momentum SGD. 

### Susan 19th November 2026

**Smoke test (friend's machine)**
- Hardware: NVIDIA RTX 4070 (12 GB), conda env `susan` (Python 3.10)
- Code: `iSogCLR/bimodal_exps/clip.py` (course codebase `csce689_iSogCLR`, branch `project`, unmodified)
- Data: subset built on Mac with `make_smoke.py` (278 MB)
  - 2,000 CC3M training pairs
  - 500 MSCOCO val pairs
  - ImageNet val: 1 image per class (1,000 classes)
- Settings: `--ita_type clip`, default optimizer AdamW, `--use_amp`, `--init_model`, tau 0.01, batch 128, 1 epoch

Training command:
```bash
python iSogCLR/bimodal_exps/clip.py --data_path ./datasets --ann_path ./clip_train --train_file cc3m_train_subset.json --train_image_root cc3m_subset_100k --output_dir output/smoke --init_model --use_amp --ita_type clip --tau_init 0.01 --eta_init 0.03 --sched cosine --no-distributed --epochs 1
```
Eval: same command + `--evaluate --checkpoint output/smoke/checkpoint_1.pth --zs_dataset imagenet --zs_datafolder ./datasets/imagenet/val`

**Results**
- Training ran end to end: loss 11.32 → 9.57 over 15 steps; checkpoint saved (`output/smoke/checkpoint_1.pth`)
- Peak GPU memory: 9.2 GB; batch 128 + AMP fits on 12 GB
- Speed: 0.89 s/step → ~11–12 min/epoch on 100k → ~6 h per 30-epoch run on a 4070
- COCO retrieval eval works (TR@1 0.2, IR@1 0.08; near zero as expected after 1 epoch on 2k pairs)
- ImageNet zero-shot eval: pending rerun

**To fix next time**
- Archives made on the Mac include hidden `._*` files that break ImageNet eval: build with `COPYFILE_DISABLE=1 tar cf ...`, or delete with `find datasets -name '._*' -delete`
- Validation metrics aren't logged during training; evaluate saved checkpoints separately and check which epochs get checkpointed before the 30-epoch runs

**Next**
- [ ] Rerun eval after deleting `._*` files; confirm ImageNet accuracy prints
- [ ] Check checkpoint-saving logic (every epoch vs. final only) for model selection
- [ ] Launch CLIP + AdamW 30-epoch baseline on lab GPU, then SogCLR + AdamW

### Susan 19th November 2026: SGD-momentum investigation

**Goal:** choose an SGD-momentum learning rate before the 30-epoch runs (assigned optimizer: SGD with momentum; teammate runs AdamW).

**Code change:** `optim_factory.py` reads `args.momentum` for `--opt momentum`, but `clip.py` had no such flag (SGD would crash). Added `--momentum` (default 0.9) after `--lr` in `clip.py` (commit pushed to repo).

**Sweep setup (all runs)**
- Data: first 10,000 pairs of the CC3M training subset (`cc3m_10k.json`); eval on full MSCOCO val (5k) + ImageNet val (50k)
- 3 epochs, 1 warmup epoch (`--warmup_epochs 1`, warmup lr 1e-5), cosine schedule
- Batch 128, AMP on, pretrained ResNet-50 + DistilBERT, seed 42
- Loss: SogCLR (γ = 0.8, fixed temperature 0.01) unless noted
- SGD: momentum 0.9, no Nesterov
- Hardware: RTX 4070 (12 GB), ~0.30 s/step
- Metric: avg of TR@1, IR@1, ImageNet top-1 on the epoch-3 checkpoint

**Results**
| Run | Loss | Optimizer | LR | WD | Final train loss | TR@1 | IR@1 | ZS top-1 | Avg |
|---|---|---|---|---|---|---|---|---|---|
| Untrained (lr 1e-9, 1 epoch) | SogCLR | AdamW | ~0 | 0.02 | 0.217 | 0.00 | 0.02 | 0.01 | 0.01 |
| **AdamW control** | SogCLR | AdamW | 2e-4 | 0.02 | 0.0030 | **1.50** | **0.51** | **2.81** | **1.61** |
| SGD | SogCLR | momentum | 0.01 | 0.02 | 0.0040 | 0.06 | 0.02 | 0.10 | 0.06 |
| SGD | SogCLR | momentum | 0.03 | 0.02 | 0.0022 | 0.04 | 0.02 | _fill_ | _fill_ |
| SGD | SogCLR | momentum | 0.1 | 0.02 | 0.0005 | _fill_ | _fill_ | _fill_ | _fill_ |
| SGD | SogCLR | momentum | 0.03 | 5e-4 | 0.0031 | 0.06 | 0.02 | 0.10 | 0.06 |
| SGD | SogCLR | momentum | 1e-4 | 5e-4 | _fill_ | 0.00 | 0.01 | 0.03 | 0.01 |
| SGD | SogCLR | momentum | 3e-4 | 5e-4 | _fill_ | 0.00 | 0.00 | 0.03 | 0.01 |
| SGD | SogCLR | momentum | 1e-3 | 5e-4 | _fill_ | 0.02 | 0.01 | 0.04 | 0.02 |
| SGD | CLIP | momentum | 0.01 | 5e-4 | 4.92 | 0.00 | 0.02 | 0.09 | 0.04 |

Chance level: ImageNet top-1 = 0.10%; COCO R@1 ≈ 0.02%.

**What was checked**
1. LR range 1e-4 → 0.1 (3 orders of magnitude): all at chance
2. Weight decay 0.02 vs 5e-4 (SGD applies decay to the gradient, so 0.02 is very strong): no difference
3. Loss swapped to CLIP: still at chance, so not a SogCLR interaction
4. Untrained baseline: also at chance, so SGD runs never moved the model to a useful state
5. Code review: parameter groups (no-decay / decay / temp-net) and the AMP grad-scaler step are standard and identical to the AdamW path; no SGD-specific bug found

**Observations**
- SGD reduces training loss (e.g. CLIP loss ~9.7 → 4.9; SogCLR loss → near 0), but learned features do not transfer to COCO or ImageNet
- AdamW in the identical setup reaches ~28× chance on ImageNet in 3 epochs
- Likely related to SGD using one global step size across very different parameter groups (pretrained CNN, pretrained transformer, randomly initialized projection heads), while Adam-type methods rescale per parameter; transformers are known to train poorly with SGD, and CLIP-style models are normally trained with Adam/AdamW. **Exact cause not identified within the time budget.**

**Decision:** stop SGD tuning; replace the second optimizer with an Adam-family alternative (RAdam / AdamP, 3-epoch sanity check first). Report SGD as a negative result with the table above.

**Logs:** `logs/sweep_sgd_lr*.log`, `logs/sweep_sgd_lr*_eval.log`, `logs/sweep_adamw_control*.log`, `logs/sweep_sgd_lr0.03_wd5e-4*.log`, `logs/sgd_cliploss` (stdout only), `output/init_baseline/`