---
name: sva-model-verification
description: >-
  Verify SVA models end-to-end (Build -> Train -> Test -> Acoustic Check -> Git Commit).
  Use before marking any SVA phase or TTS/ASR/Brain model update complete.
---

# SVA Model & Audio Verification Gate

Every model or pipeline change in `d:\voice` must pass these checks before committing:

1. **Unit & Integration Tests**:
   ```powershell
   python -m pytest tests/ -v
   ```
2. **Checkpoint Compatibility**:
   - Confirm `load_sva_models("d:/voice/checkpoints")` loads without silent mismatches.
3. **Audio Output Inspection (for TTS/Pipeline changes)**:
   - Generate a test `.wav`, inspect it with `read_file` to visually check the waveform, and check RMS + spectral energy (`80-300 Hz` vs `300-3000 Hz`) so silence, clipping, or tail buzz are caught immediately.
4. **Git Commit**:
   - Commit verified code/configs/docs (`checkpoints/` and large `.wav` files remain gitignored).
