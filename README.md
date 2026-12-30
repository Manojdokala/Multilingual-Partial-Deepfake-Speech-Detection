<div align="center">

# Multilingual Partial Deepfake Speech Detection & Localization

**VoxTrace** — Utterance-level deepfake speech detection & **20 ms frame-level partial-spoof localization** across **English, German, and Spanish** (`HQ-MPSD`) with cross-dataset generalization testing on **`PartialSpoof` (`71,237` clips)**.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-deepfake--speech--detection.vercel.app-06b6d4?style=for-the-badge&logo=vercel&logoColor=white)](https://deepfake-speech-detection.vercel.app/)
[![Python](https://img.shields.io/badge/Python-3.14.3-3776AB?style=for-the-badge&logo=python&logoColor=white)](ml/environment_info.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2Bcu128-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](ml/requirements_final.txt)
[![React](https://img.shields.io/badge/React-19%20%2B%20Vite-61DAFB?style=for-the-badge&logo=react&logoColor=black)](package.json)

**[Launch Live Web App →](https://deepfake-speech-detection.vercel.app/)** · **[Results & Figures](#-final-results-phase-10c)** · **[Architecture](#-system-architecture)** · **[Reproducibility](docs/reproducibility.md)**

</div>

---

## Overview

Modern speech synthesis attacks increasingly insert **short spoofed segments inside otherwise genuine recordings** (*partial spoofing*). Utterance-only detectors struggle to pinpoint manipulated intervals and often fail under cross-dataset domain shift.

This 4-2 semester research project builds and rigorously evaluates an end-to-end multilingual detection and localization framework across **80,857 locked test recordings**:

- **Backbone:** Frozen `facebook/wav2vec2-xls-r-300m` (pinned revision `1a640f32ac3e39899438a2931f9924c02f080a54`, 16 kHz, 20 ms hop)
- **Proposed Model (`complete_refined`):** `AdaptiveHybrid` fusing frozen XLS-R representations with log-Mel spectral features & 3 acoustic descriptors via a learned adaptive fusion gate, multi-scale temporal gate, BCE + Dice localization objective, and GRL language-adversarial head
- **Controls & Baselines:** `logmel_baseline` (Log-Mel TCN), 5 targeted Phase 7/8 ablations, and a matched frozen `xlsr_only_control` (Phase 10A–10C, 3 random seeds)
- **Live Interactive Showcase:** Animated Vercel web app (**VoxTrace**) featuring a real-time waveform scanner, frame-by-frame playback alerts, 5 verified Phase 8 test clips, interactive Recharts benchmarks, ablation explorer, and optional live GPU backend connection

---

## Final Results (Phase 10C)

Evaluated on the **full locked test splits** (`9,620` HQ-MPSD internal + `71,237` PartialSpoof external = **`80,857` recordings**).  
All thresholds were fitted strictly on **HQ-MPSD validation only** — zero test-set threshold tuning. Values are **mean ± sample SD across 3 seeds (`42, 43, 44`)**.

| Dataset | Model | Utterance AUC ↑ | EER ↓ | Balanced Acc* ↑ | Partial Frame F1* ↑ | Partial Frame AP ↑ | Clip Macro IoU* ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| **HQ-MPSD Internal** (`n = 9,620`) | `logmel_baseline` | 95.13±1.03% | 12.42±1.38% | 86.83±1.80% | 65.64±0.95% | 68.77±1.29% | 49.87±1.07% |
| **HQ-MPSD Internal** (`n = 9,620`) | `complete_refined` | **99.87±0.07%** | **1.54±0.51%** | **98.42±0.56%** | **79.61±0.40%** | **83.60±0.84%** | **67.68±0.59%** |
| **HQ-MPSD Internal** (`n = 9,620`) | `xlsr_only_control` | 99.79±0.09% | 1.87±0.42% | 97.71±0.57% | 78.29±0.11% | 82.38±0.61% | 66.07±0.20% |
| **PartialSpoof External** (`n = 71,237`) | `logmel_baseline` | 49.83±11.86% | 50.62±8.67% | 49.33±6.23% | 49.07±1.90% | 46.06±1.04% | 29.09±1.76% |
| **PartialSpoof External** (`n = 71,237`) | `complete_refined` | 95.02±0.63% | 11.30±0.94% | **86.50±2.28%** | **65.30±1.72%** | 68.21±2.61% | 43.17±2.23% |
| **PartialSpoof External** (`n = 71,237`) | `xlsr_only_control` | **96.02±0.39%** | **10.23±0.53%** | 85.25±0.79% | 64.24±0.19% | **71.80±1.60%** | **45.42±0.19%** |

*\*Evaluated at the locked HQ-MPSD validation threshold.*

> **Key Empirical Finding:** Both XLS-R models vastly outperform the Log-Mel TCN baseline cross-dataset (`~95–96%` vs. `49.83%` AUC). While **`complete_refined`** slightly edges out **`xlsr_only_control`** in-domain on HQ-MPSD (`+1.32%` Partial F1, `+1.22%` Partial AP, `+1.61%` Macro IoU), the simpler **`xlsr_only_control`** outperforms the hybrid on external **PartialSpoof** ranking and localization metrics (`+1.01%` AUC, `-1.07%` EER, `+3.59%` Partial AP, `+2.24%` Macro IoU).

### Visualizations

| 3-Seed Model Comparison (Phase 10C) | Paired Differences (Hybrid − XLS-R Control) |
| :---: | :---: |
| ![Phase 10C Comparison](results/graphs/01_phase10c_model_comparison.png) | ![Paired Differences](results/graphs/03_phase10c_paired_differences.png) |

| Phase 8 Ablation Study (Seed 42) | Per-Language Breakdown (HQ-MPSD) |
| :---: | :---: |
| ![Phase 8 Ablations](results/graphs/02_phase8_ablation_study.png) | ![Per-Language Breakdown](results/graphs/04_hq_per_language_breakdown.png) |

<p align="center">
  <img src="results/graphs/05_confusion_matrices_seed42.png" alt="Confusion Matrices (Seed 42)" width="82%" />
</p>

---

## System Architecture

```mermaid
flowchart LR
    A["16 kHz Mono Speech"] --> B["Aligned 20 ms Framing<br/>(hop=320, RF=400)"]
    B --> C["Frozen XLS-R-300M<br/>[B, T, 1024] (fp16)"]
    B --> D["Log-Mel + 3 Acoustic<br/>Descriptors"]
    C --> E["Adaptive Fusion Gate"]
    D --> E
    E --> F["Multi-Scale Temporal Gate"]
    F --> G["Frame Spoof Head<br/>(20 ms localization)"]
    F --> H["Utterance Spoof Head<br/>(clip detection)"]
    F --> I["GRL Language Head<br/>(EN / DE / ES)"]
```

- **Training Split:** `5,400` balanced HQ-MPSD utterances (`600` per language × class)
- **Validation Split:** `1,350` speaker/source-disjoint HQ-MPSD utterances (model selection & threshold locking only)
- **Optimization:** 5 epochs, batch size 2, gradient accumulation 4, AdamW (`lr = 3e-4`, `weight_decay = 1e-4`), BCE + Dice localization + utterance + GRL loss

---

## Live Web App (VoxTrace)

**Live URL:** **[https://deepfake-speech-detection.vercel.app/](https://deepfake-speech-detection.vercel.app/)**

- **Live Deepfake Detection Showcase:** Interactive animated laser scanner across **5 real Phase 8 test clips** covering **Authentic Speech** (`0.00064`), **Partial Spoof** (External, German, Spanish), and **Full Deepfake** (`0.9997`), with live 20 ms frame playback alerts
- **Analyzer Studio:** Clickable waveform scrubber, real-time Web Audio FFT spectrum, baseline comparison, JSON/CSV report export, and drag-and-drop audio upload
- **Interactive Research Views:** Phase 10C 3-seed explorer, Phase 8 7-model ablation matrix, EN/DE/ES breakdowns, locked-threshold confusion matrices, interactive architecture flow, and SHA-256 hash vault

### Run the Web App Locally
```bash
npm install
npm run dev
```

### Live Neural Inference on Uploaded Files
Because Vercel serverless functions cannot host a 1.21 GB CUDA PyTorch model, uploaded recordings in standalone Vercel mode run client-side acoustic analysis (never fabricating fake deepfake scores). To run **real GPU PyTorch XLS-R inference** on your own uploaded audio:
1. From the full local project directory, run `Run_Analyzer_Public.cmd` (starts `ml/application/serve_analyzer.py --allow-cors` on port `8765`).
2. For the live Vercel URL, expose port `8765` over HTTPS (e.g., `cloudflared tunnel --url http://127.0.0.1:8765`).
3. Paste that HTTPS URL into **Showcase Mode → Backend Connector** in the web app (or set `VITE_API_URL` in Vercel).

---

## Repository Structure

```text
├── src/                        # React 19 + Framer Motion + Recharts frontend (VoxTrace)
│   ├── components/             # AmbientWaveformCanvas, DetectionShowcase, Navbar, BackendModal
│   ├── views/                  # Overview (Detect), AnalyzerStudio, Benchmarks, Ablations, Architecture
│   └── data/                   # Verified compact metrics.json & 5-clip examples.json
├── public/examples/            # 5 real 16 kHz audio clips from Phase 8 test shards (~732 KB)
├── ml/                         # Full PyTorch ML & backend source code (Phases 1–10C)
│   ├── application/            # Local GPU analyzer engine & CORS-capable HTTP server
│   ├── models/                 # AdaptiveHybrid & ablation architectures
│   ├── preprocessing/          # Manifest builders & 20 ms frame alignment
│   ├── training/               # Baseline, hybrid, localization, expanded & ablation loops
│   ├── evaluation/             # Sharded independent test runner & metrics
│   ├── phase10/                # Matched XLS-R-only control & 3-seed follow-up pipeline
│   ├── scripts/                # Project audit & matplotlib figure generator
│   ├── configs/, tests/        # Config & unit tests
│   ├── requirements_final.txt  # Pinned Python dependencies
│   └── environment_info.txt    # Hardware & CUDA versions
├── results/
│   ├── graphs/                 # 5 publication-ready PNG figures
│   └── metrics/                # Verified Phase 6–10C JSON reports (no large .npz shards)
├── docs/
│   ├── manifest_contract.md    # Dataset manifest schema contract
│   └── reproducibility.md      # SHA-256 hashes, plan fingerprints & phase log
├── package.json                # Frontend dependencies & Vite scripts
└── vercel.json                 # Vercel SPA routing & example caching rules
```

*(Note: Raw audio datasets (~40 GB), cached features (~8.9 GB), trained `.pt` checkpoints, and raw `.npz` prediction shards are intentionally excluded from Git to keep this repository lightweight and reproducible.)*

---

## Project Timeline

| Phase | Milestone | Status |
|---|---|---|
| 1–2 | Dataset audit, speaker-disjoint HQ-MPSD v2 manifests | Complete |
| 3 | PartialSpoof v3 external test manifests & Log-Mel TCN baseline | Complete |
| 4–5 | AdaptiveHybrid pilot & localization objective refinement | Complete |
| 6–7 | Expanded HQ-MPSD training & 5 component ablations | Complete |
| 8 | Full locked independent test (`9,620` HQ + `71,237` PartialSpoof) | Complete |
| 9 | Local GPU Deepfake Speech Analyzer web server | Complete |
| 10A–10C | Matched XLS-R-only control, 3-seed repeats & full follow-up test | Complete |
| Deploy | **VoxTrace** interactive animated web app live on Vercel | Live |

---

## Known Limitations

- **HQ-MPSD label mapping:** Native numeric codes (`0` = bona fide, `1` = spoof, `2`/unknown = masked) are empirically corroborated ([hq_label_audit.json](results/metrics/expanded_hq/hq_label_audit.json)) but not yet confirmed by the original dataset authors.
- **English partial annotations:** HQ-MPSD English lacks frame-level partial-spoof labels (HQ partial localization covers German & Spanish only).
- **Test-set exposure:** Phase 10C evaluated on the same test splits previously observed in Phase 8 — reported transparently as a fixed follow-up comparison with zero test tuning.
- **Score calibration:** Raw output scores are uncalibrated model scores, not forensic probabilities or legal proof of authenticity.
- **Three-seed variation:** Sample SD across 3 seeds captures initialization/order variance on fixed splits, not statistical confidence intervals.
