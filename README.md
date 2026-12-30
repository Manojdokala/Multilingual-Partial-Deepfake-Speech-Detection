# VoxTrace — Deepfake Speech Forensics Web App (Vercel-Ready)

An animated, modern React + Vite + Framer Motion + Recharts research console built from the verified Phase 8 & Phase 10C results of this project.

## Run Locally
```bash
cd web-app
npm install
npm run dev
```

## Build for Production
```bash
npm run build
```

## Deploy to Vercel
1. Push `web-app/` (or the repository) to GitHub.
2. Go to [vercel.com/new](https://vercel.com/new) and import the repository.
3. Set **Root Directory** to `web-app`.
4. Leave **Framework Preset** as `Vite` (`npm run build`, Output Directory: `dist`).
5. Click **Deploy** — `vercel.json` is already configured.

### Notes on Live Inference
- On Vercel, **all 4 real dataset example clips** (`HQ-MPSD` & `PartialSpoof`) work out-of-the-box with audio playback, live FFT spectrum visualization, clickable waveform scrubbing, real 20 ms frame scores, and JSON/CSV export.
- Any uploaded WAV/FLAC/MP3 runs **real client-side Web Audio API acoustic analysis** (waveform, spectrum, RMS/peak/crest/ZCR) with zero fabricated neural scores.
- Because Vercel has no CUDA GPU and cannot bundle the 1.21 GB PyTorch `wav2vec2-xls-r-300m` encoder, click **Showcase Mode → Backend Connector** in the navbar if you want to connect your local `Run_Analyzer.cmd` GPU backend (e.g., via Cloudflare Tunnel or ngrok) for live neural inference.
