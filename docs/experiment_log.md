# Experiment log

Short dated notes on what we ran and what we found. Full results are in the
README and in `results/`. Unless noted, runs use 30 epochs, batch 128, lr 2e-4,
weight decay 0.02, seed 42, on an RTX 4070 (about 2 h per run). Exception: the
three AdamW baselines are Nivriti's runs on a Kaggle Tesla T4
(`notebooks/kaggle_*_adamw.ipynb`).
Score = average of MSCOCO I→T R@1, T→I R@1 and ImageNet zero-shot top-1 (validation).

### Nov 11: setup
- Downloaded the course data (CC3M 100k, MSCOCO val, ImageNet val) and set up the repo.
- Course reference scores to aim for: CLIP 14.22, SogCLR 16.55.

### Nov 17: code
- Cloned the course code (`csce689_iSogCLR`, branch `project`). Losses: `clip`, `sogclr`, `isogclr_new`.

### Nov 19: smoke test and SGD study
- Smoke test (2k training pairs, 1 epoch) ran end to end. Peak GPU memory about 9 GB.
- Fix: `clip.py` had no `--momentum` flag, so `--opt momentum` crashed. Added it (default 0.9).
- **SGD with momentum failed.** 3-epoch sweep on 10k pairs: learning rates 1e-4 to 0.1,
  weight decay 0.02 and 5e-4, SogCLR and CLIP losses. Every run stayed at chance
  (ImageNet ≤ 0.10%), although the training loss went down. AdamW in the same setup
  reached 1.61. Cause not found. Logs: `results/train_logs/sweep_*`.
- Screened replacements (same 3-epoch setup): AdamP 1.74, AdamW 1.61, RAdam 0.22.
  **Chose AdamP** as the second optimizer.

### Nov 20: main grid
| Loss | AdamW | AdamP |
|---|---|---|
| CLIP | 14.53 | 14.20 |
| SogCLR | 16.15 | 16.18 |
| iSogCLR | **17.13** | 17.01 |
- iSogCLR > SogCLR > CLIP with both optimizers. AdamW and AdamP are within 0.33.
- Learnable temperature for CLIP + AdamW: **14.90** (+0.37); τ rose from 0.010 to 0.017.
  With SogCLR, τ stayed at 0.01 (no gradient), so we dropped it.

### Dec 4: temperature step and γ annealing
- Found that iSogCLR's temperature step η is hard-coded to 1e-5 (`--eta_init` is ignored).
  Made it configurable with `ISOGCLR_ETA` (default unchanged).
- Added a γ schedule (`ISOGCLR_GAMMA_START/END`), inspired by FastCLIP.
- iSogCLR + AdamW, γ linear 1.0 → 0.8: **17.42** (+0.29 over 17.13), mostly from ImageNet.

### Dec 5: more γ runs and caption dropout
- γ 1.0 → 0.8 with AdamP: 17.33 (+0.32 over 17.01). The gain held with both optimizers.
- γ 1.0 → 0.5: 17.01. Lowering γ further hurt.
- Caption word dropout 20% (`CAPTION_DROPOUT`): 16.57 with fixed γ (−0.56),
  16.98 with annealed γ (−0.44). Hurt in both settings.

### Dec 8: optimizer screen and cosine γ
- Ran Nivriti's 3-epoch screen: AdamP 1.71, AdamW 1.60, Lion 0.57, Adam 0.28, RMSprop 0.04.
  Results: `results/screening/`.
- FastCLIP-style cosine γ, 1.0 → 0.2 by epoch 15: 16.80. Best I→T R@1 of any run
  (15.04), but ImageNet dropped.
- Recorded the presentation with 17.42 as our final model.

### Dec 9: runs finished after the presentation
| iSogCLR + AdamW | Score |
|---|---|
| η = 1e-4, γ 1.0 → 0.8 | **18.17** (best; improves all three metrics) |
| η = 1e-4, fixed γ | 17.77 |
| ρ = 4, γ 1.0 → 0.8 | 17.60 (within noise) |
| lr 3e-4, γ 1.0 → 0.8 | 16.35 |
- The larger η and annealed γ each help, and together they add up (+1.04 over 17.13).
- **New final model: 18.17.**
- Evaluated epochs 5–25 for the final model (`results/val_curves/`).
- An η = 1e-3 run was started but not completed.