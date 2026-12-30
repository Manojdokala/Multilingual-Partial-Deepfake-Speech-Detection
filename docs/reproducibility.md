# Reproducibility & Verification Record

This document records the exact environment, pinned pretrained weights, locked evaluation fingerprints, and checkpoint SHA-256 hashes verified across Phases 6–10C.

## Compute Environment
- **Python:** `3.14.3` (Windows x64)
- **PyTorch:** `2.11.0+cu128` (CUDA `12.8`)
- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU`
- **Pinned dependencies:** See [`../ml/requirements_final.txt`](../ml/requirements_final.txt)

## Pinned Pretrained Encoder
- **Model ID:** `facebook/wav2vec2-xls-r-300m`
- **Revision:** `1a640f32ac3e39899438a2931f9924c02f080a54`
- **Geometry:** `hidden_size = 1024`, `sample_rate = 16000`, `hop_samples = 320` (20 ms), `receptive_field_samples = 400`
- **Mode:** Frozen feature extractor (`float16` cached)

## Locked Evaluation Fingerprints
- **HQ-MPSD Expanded Selection Fingerprint:** `0c9612ac12409d723d98`
- **Phase 8 Locked Test Plan Fingerprint:** `64ea273576d72226d53fdcda`
- **Phase 10C Follow-Up Test Plan Fingerprint:** `3237b898b3bcd903eb4eb643`

## Locked Thresholds (Seed 42 `complete_refined`, HQ-MPSD Validation Only)
- **Utterance EER threshold:** `0.9906` (exact value stored in `results/metrics/independent_test/locked_test_plan.json`)
- **Partial-frame max-F1 threshold:** `0.4874`

## Selected Checkpoint SHA-256 Hashes

### Phase 8 Reused Seed-42 Checkpoints
| Model | SHA-256 |
|---|---|
| `logmel_baseline_seed42` | `7876fd5282e2c4b7a4251d025cdee43cb4f176ac1d0a5da3f7849ddade8ea81a` |
| `complete_refined_seed42` | `1caf77cf0631eedb6eec67e134df24e0a0530040b57a49025ade2d215a49b449` |

### Phase 10C Evaluated Checkpoints
| Model | SHA-256 |
|---|---|
| `xlsr_only_control_seed42` | `99f92496cee3c275c2d5e7e3daa321361c47bbb4be6c240c4e33f43c22517c65` |
| `logmel_baseline_seed43` | `b3b9df59a3829e7e191dd2e77641d03fc6138d917c65190eef7a60d93b0cdd8e` |
| `complete_refined_seed43` | `e68537dded781f1e64d2eda7ffbedbfa9dbd59c3c6d127351070f107fe8b6fd4` |
| `xlsr_only_control_seed43` | `125696024ce7cc228b6fdc6ee78ea479823feb0b21aaf2ea8f8d2add066e85b6` |
| `logmel_baseline_seed44` | `44a1c71a12c4cdaeee560f754c4819689883d9e8abcb6ad7c2d390b4e60f10b2` |
| `complete_refined_seed44` | `1ee18c52426420ec7cec3f4d9fc171b78a37fd2e1d789062006fc3f0169fbad6` |
| `xlsr_only_control_seed44` | `9359096cbe3c271a6f1d8a606154db312c7b051d70a8c2d7522005095c2a148b` |

## Regenerating Figures
All 5 PNG charts under `results/graphs/` are generated directly from the verified JSON reports via:
```bash
python ml/scripts/generate_graphs.py
```
