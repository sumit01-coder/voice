---
name: sva-kaggle-training
description: >-
  Push, monitor, and download SVA (Self-developed Voice AI) GPU training kernels
  on Kaggle (SVA-Brain, SVA-ASR, SVA-TTS Acoustic, and HiFi-GAN Vocoder).
  Use when training SVA models on Kaggle or checking/downloading Kaggle checkpoints.
---

# SVA Kaggle GPU Training Workflow

## Prerequisites
- Kaggle CLI path: `$env:APPDATA\Python\Python313\Scripts\kaggle.exe`
- Token file: `$env:USERPROFILE\.kaggle\access_token`
- Output directory: `d:\voice\checkpoints\`

## Procedure
1. **Create Kernel Folder** under `d:\voice\experiments\<kernel_name>\` with:
   - `kernel-metadata.json` (`enable_gpu: true`, `enable_internet: false`, attached Kaggle `dataset_sources`, and `title` matching `id` slug).
   - Self-contained PyTorch training script whose architecture keys match `models/brain/`, `models/asr/`, or `models/tts/`.
2. **Push Kernel**:
   ```powershell
   & "$env:APPDATA\Python\Python313\Scripts\kaggle.exe" kernels push -p d:\voice\experiments\<kernel_name>
   ```
3. **Monitor via Subagent**:
   - Launch a `self` subagent that checks `kaggle.exe kernels status <slug>` and uses `schedule(DurationSeconds=60..90)` (never shell `sleep`) until `COMPLETE`.
4. **Download & Verify**:
   ```powershell
   & "$env:APPDATA\Python\Python313\Scripts\kaggle.exe" kernels output <slug> -p d:\voice\checkpoints --force
   ```
   - Verify checkpoint loading with `inference/model_loader.py` and run `python -m pytest tests/ -q`.
