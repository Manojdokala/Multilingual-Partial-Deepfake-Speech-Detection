import React, { useEffect, useMemo, useRef, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ReferenceLine,
  ReferenceArea,
  CartesianGrid,
} from 'recharts';
import {
  Upload,
  Play,
  Pause,
  Download,
  FileSpreadsheet,
  ShieldAlert,
  ShieldCheck,
  Radio,
  Activity,
  Server,
  Sparkles,
  RotateCcw,
} from 'lucide-react';
import examplesData from '../data/examples.json';

function computeClientAcousticStats(audioBuffer) {
  const ch = audioBuffer.getChannelData(0);
  const n = ch.length;
  let sumSq = 0;
  let peak = 0;
  let zcr = 0;
  for (let i = 0; i < n; i++) {
    const v = ch[i];
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
    if (i > 0 && ((ch[i - 1] >= 0 && v < 0) || (ch[i - 1] < 0 && v >= 0))) zcr++;
  }
  const rms = Math.sqrt(sumSq / Math.max(1, n));
  const bins = 160;
  const step = Math.max(1, Math.floor(n / bins));
  const env = [];
  for (let b = 0; b < bins; b++) {
    let mn = 0;
    let mx = 0;
    const start = b * step;
    const end = Math.min(n, start + step);
    for (let i = start; i < end; i++) {
      if (ch[i] < mn) mn = ch[i];
      if (ch[i] > mx) mx = ch[i];
    }
    const norm = peak || 1;
    env.push([Number((mn / norm).toFixed(3)), Number((mx / norm).toFixed(3))]);
  }
  return {
    duration_s: audioBuffer.duration,
    sample_rate: audioBuffer.sampleRate,
    rms_db: 20 * Math.log10(Math.max(rms, 1e-6)),
    peak_db: 20 * Math.log10(Math.max(peak, 1e-6)),
    zcr_rate: (zcr / Math.max(1, audioBuffer.duration)).toFixed(0),
    crest_db: 20 * Math.log10(Math.max(peak / Math.max(rms, 1e-6), 1)),
    waveform_envelope: env,
  };
}

function downloadBlob(content, filename, type) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export default function AnalyzerStudioView({ apiUrl, backendStatus, onOpenBackend }) {
  const [selectedId, setSelectedId] = useState(examplesData[0]?.id || null);
  const [customResult, setCustomResult] = useState(null); // uploaded / live backend result
  const [isDragging, setIsDragging] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState('');
  const [showBaseline, setShowBaseline] = useState(true);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  const audioRef = useRef(null);
  const spectrumCanvasRef = useRef(null);
  const audioCtxRef = useRef(null);
  const analyserRef = useRef(null);
  const sourceNodeRef = useRef(null);
  const rafRef = useRef(0);

  const activeData = useMemo(() => {
    if (customResult) return customResult;
    return examplesData.find((e) => e.id === selectedId) || examplesData[0];
  }, [customResult, selectedId]);

  const audioSrc = customResult?.audio_url || activeData?.audio_url || '';

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(activeData?.duration_s || 0);
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
  }, [audioSrc, activeData?.duration_s]);

  // Live FFT spectrum animation using Web Audio API
  useEffect(() => {
    const canvas = spectrumCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const draw = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      if (canvas.width !== Math.floor(rect.width * dpr)) {
        canvas.width = Math.floor(rect.width * dpr);
        canvas.height = Math.floor(rect.height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, rect.width, rect.height);

      const barCount = 64;
      const gap = 3;
      const bw = Math.max(2, (rect.width - gap * (barCount - 1)) / barCount);

      if (analyserRef.current && isPlaying) {
        const buf = new Uint8Array(analyserRef.current.frequencyBinCount);
        analyserRef.current.getByteFrequencyData(buf);
        for (let i = 0; i < barCount; i++) {
          const v = buf[Math.floor((i / barCount) * buf.length * 0.72)] / 255;
          const bh = Math.max(3, v * rect.height * 0.92);
          const grad = ctx.createLinearGradient(0, rect.height, 0, rect.height - bh);
          grad.addColorStop(0, '#0ea5e9');
          grad.addColorStop(0.6, '#22d3ee');
          grad.addColorStop(1, '#2dd4bf');
          ctx.fillStyle = grad;
          ctx.fillRect(i * (bw + gap), rect.height - bh, bw, bh);
        }
      } else {
        const t = performance.now() * 0.002;
        for (let i = 0; i < barCount; i++) {
          const v = 0.08 + 0.09 * Math.abs(Math.sin(t + i * 0.28));
          const bh = v * rect.height;
          ctx.fillStyle = 'rgba(34, 211, 238, 0.22)';
          ctx.fillRect(i * (bw + gap), rect.height - bh, bw, bh);
        }
      }
      rafRef.current = requestAnimationFrame(draw);
    };
    rafRef.current = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafRef.current);
  }, [isPlaying]);

  const ensureAudioGraph = () => {
    const el = audioRef.current;
    if (!el || sourceNodeRef.current) return;
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      const src = ctx.createMediaElementSource(el);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      analyser.smoothingTimeConstant = 0.8;
      src.connect(analyser);
      analyser.connect(ctx.destination);
      audioCtxRef.current = ctx;
      analyserRef.current = analyser;
      sourceNodeRef.current = src;
    } catch {
      // Fallback: audio still plays even if analyser fails
    }
  };

  const togglePlay = async () => {
    const el = audioRef.current;
    if (!el || !audioSrc) return;
    ensureAudioGraph();
    if (audioCtxRef.current?.state === 'suspended') {
      await audioCtxRef.current.resume().catch(() => {});
    }
    if (el.paused) {
      await el.play().catch(() => {});
      setIsPlaying(true);
    } else {
      el.pause();
      setIsPlaying(false);
    }
  };

  const seekTo = (timeS) => {
    const el = audioRef.current;
    if (!el) return;
    const clamped = Math.max(0, Math.min(duration || activeData?.duration_s || 0, timeS));
    el.currentTime = clamped;
    setCurrentTime(clamped);
  };

  const playSegment = async (startS) => {
    seekTo(startS);
    const el = audioRef.current;
    if (!el) return;
    ensureAudioGraph();
    if (audioCtxRef.current?.state === 'suspended') {
      await audioCtxRef.current.resume().catch(() => {});
    }
    await el.play().catch(() => {});
    setIsPlaying(true);
  };

  const handleFile = async (file) => {
    if (!file) return;
    setError('');
    if (file.size > 25 * 1024 * 1024) {
      setError('Please choose an audio clip no larger than 25 MB.');
      return;
    }
    setAnalyzing(true);
    const objectUrl = URL.createObjectURL(file);

    try {
      // Try live GPU backend if connected
      if (backendStatus?.connected && apiUrl) {
        const res = await fetch(`${apiUrl}/api/analyze`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/octet-stream',
            'X-Filename': encodeURIComponent(file.name),
          },
          body: await file.arrayBuffer(),
        });
        if (!res.ok) {
          const j = await res.json().catch(() => ({}));
          throw new Error(j.error || `Backend error ${res.status}`);
        }
        const live = await res.json();
        const rawEnv = live.waveform || live.waveform_envelope || [];
        const step = Math.max(1, Math.floor(rawEnv.length / 180));
        const compactEnv = rawEnv.length > 200 ? rawEnv.filter((_, idx) => idx % step === 0) : rawEnv;
        const playableUrl = live.audio_wav_base64
          ? `data:audio/wav;base64,${live.audio_wav_base64}`
          : objectUrl;
        setCustomResult({
          id: 'live-upload',
          title: file.name,
          dataset: 'Live GPU Inference (XLS-R Hybrid)',
          language: 'Uploaded Audio',
          audio_url: playableUrl,
          duration_s: live.duration_s,
          sample_rate: live.sample_rate || 16000,
          utterance_score_hybrid: live.utterance_score,
          utterance_flagged: Boolean(live.utterance_flagged),
          utterance_threshold: live.utterance_threshold ?? 0.9906,
          frame_threshold: live.frame_threshold ?? 0.4874,
          frame_scores_hybrid: live.frame_scores || [],
          waveform_envelope: compactEnv,
          flagged_regions: live.flagged_regions || [],
          flagged_duration_s: live.flagged_duration_s ?? 0,
          flagged_fraction: live.flagged_fraction ?? 0,
          analysis_seconds: live.analysis_seconds,
          checkpoint_sha256: live.checkpoint_sha256,
          reference_regions: [],
          mode: 'live_gpu',
        });
        return;
      }

      // Standalone Vercel mode: REAL Web Audio API acoustic forensics (zero fake neural predictions!)
      const arr = await file.arrayBuffer();
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      const decoded = await ctx.decodeAudioData(arr.slice(0));
      const stats = computeClientAcousticStats(decoded);
      await ctx.close().catch(() => {});

      setCustomResult({
        id: 'client-preview',
        title: file.name,
        dataset: 'Browser Acoustic Preview',
        language: 'Local File',
        audio_url: objectUrl,
        duration_s: stats.duration_s,
        sample_rate: stats.sample_rate,
        waveform_envelope: stats.waveform_envelope,
        acoustic_stats: stats,
        flagged_regions: [],
        reference_regions: [],
        frame_scores_hybrid: [],
        mode: 'client_preview',
      });
    } catch (err) {
      setError(err?.message || 'Unable to decode audio file. Try WAV, FLAC, or MP3.');
    } finally {
      setAnalyzing(false);
    }
  };

  const timelineData = useMemo(() => {
    const sc = activeData?.frame_scores_hybrid || [];
    const sb = activeData?.frame_scores_baseline || [];
    return sc.map((v, i) => ({
      time: Number((i * 0.02).toFixed(2)),
      hybrid: Number(v.toFixed(4)),
      baseline: sb[i] !== undefined ? Number(sb[i].toFixed(4)) : null,
    }));
  }, [activeData]);

  const exportJSON = () => {
    if (!activeData) return;
    downloadBlob(
      JSON.stringify(activeData, null, 2),
      `voxtrace_${activeData.id}.json`,
      'application/json'
    );
  };

  const exportCSV = () => {
    if (!activeData) return;
    const rows = ['region_index,start_s,end_s,duration_s'];
    (activeData.flagged_regions || []).forEach((r, i) => {
      rows.push(`${i + 1},${r.start_s},${r.end_s},${(r.end_s - r.start_s).toFixed(3)}`);
    });
    downloadBlob(rows.join('\n'), `voxtrace_${activeData.id}_intervals.csv`, 'text/csv');
  };

  const hasNeuralScores = (activeData?.frame_scores_hybrid?.length || 0) > 0;
  const spoofFrameCount = hasNeuralScores
    ? activeData.frame_scores_hybrid.filter((s) => s >= (activeData.frame_threshold ?? 0.5)).length
    : 0;
  const spoofFramePct = hasNeuralScores
    ? (spoofFrameCount / activeData.frame_scores_hybrid.length) * 100
    : 0;
  const isFlagged =
    hasNeuralScores &&
    (activeData.utterance_flagged !== undefined
      ? activeData.utterance_flagged
      : activeData.utterance_score_hybrid >= (activeData.utterance_threshold ?? 0.5));
  const verdictLabel = !hasNeuralScores
    ? 'DETECTION SERVER NOT CONNECTED'
    : isFlagged && spoofFramePct >= 72
    ? 'DEEPFAKE DETECTED'
    : isFlagged || spoofFrameCount > 0
    ? 'PARTIAL SPOOF DETECTED'
    : 'AUTHENTIC SPEECH';
  const currentFrameIdx = hasNeuralScores
    ? Math.min(Math.max(0, Math.floor(currentTime / 0.02)), activeData.frame_scores_hybrid.length - 1)
    : 0;
  const currentFrameScore = hasNeuralScores ? activeData.frame_scores_hybrid[currentFrameIdx] ?? 0 : 0;
  const currentFrameSpoofed = hasNeuralScores && currentFrameScore >= (activeData.frame_threshold ?? 0.5);
  const progressPct =
    duration > 0 ? Math.min(100, (currentTime / duration) * 100) : 0;

  return (
    <div className="space-y-6 pb-12">
      <audio
        ref={audioRef}
        src={audioSrc}
        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || activeData?.duration_s || 0)}
        onEnded={() => setIsPlaying(false)}
        className="hidden"
      />

      {/* Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <div className="text-xs font-semibold uppercase tracking-[0.2em] text-cyan-400">
            Interactive Audio Forensics Console
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold text-white sm:text-3xl">
            Analyzer Studio
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Play real verified test examples with 20 ms model scores, or drop your own audio file.
          </p>
        </div>

        <button
          onClick={onOpenBackend}
          className="inline-flex items-center gap-2 self-start rounded-xl border border-slate-700 bg-obsidian-900/80 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-cyan-400/40"
        >
          <Server className="h-3.5 w-3.5 text-cyan-400" />
          {backendStatus?.connected ? 'Connected: Live GPU' : 'Connect Local GPU Server'}
        </button>
      </div>

      {/* Top Selector Strip: Examples + Dropzone */}
      <div className="grid gap-4 lg:grid-cols-12">
        <div className="glass-panel rounded-2xl p-4 lg:col-span-7">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Verified Phase 8 Test Examples
            </span>
            {customResult && (
              <button
                onClick={() => setCustomResult(null)}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-cyan-400 hover:text-cyan-300"
              >
                <RotateCcw className="h-3 w-3" /> Back to examples
              </button>
            )}
          </div>
          <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {examplesData.map((ex) => {
              const active = !customResult && selectedId === ex.id;
              const isFullFake = ex.category === 'full_fake';
              const isPartial = ex.category === 'partial_fake' || (!isFullFake && ex.reference_regions?.length > 0);
              return (
                <button
                  key={ex.id}
                  onClick={() => {
                    setCustomResult(null);
                    setSelectedId(ex.id);
                    setError('');
                  }}
                  className={`rounded-xl border p-3 text-left transition-all ${
                    active
                      ? 'border-cyan-400/60 bg-cyan-500/12 shadow-glow'
                      : 'border-slate-800 bg-obsidian-900/70 hover:border-slate-600'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                      {ex.dataset} · {ex.language.slice(0, 2).toUpperCase()}
                    </span>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                        isFullFake
                          ? 'bg-rose-500/15 text-rose-300'
                          : isPartial
                          ? 'bg-amber-500/15 text-amber-300'
                          : 'bg-emerald-500/15 text-emerald-300'
                      }`}
                    >
                      {isFullFake ? 'Full Fake' : isPartial ? 'Partial' : 'Genuine'}
                    </span>
                  </div>
                  <div className="mt-1 truncate text-xs font-semibold text-white">{ex.title}</div>
                  <div className="mt-0.5 font-mono text-[10px] text-slate-400">
                    {ex.duration_s.toFixed(2)}s · {ex.frame_scores_hybrid.length} frames
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Upload Dropzone */}
        <label
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            handleFile(e.dataTransfer.files?.[0]);
          }}
          className={`glass-panel flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-5 text-center transition-all lg:col-span-5 ${
            isDragging
              ? 'border-cyan-400 bg-cyan-500/10'
              : 'border-slate-700/80 hover:border-cyan-400/50'
          }`}
        >
          <input
            type="file"
            accept="audio/*"
            className="hidden"
            onChange={(e) => handleFile(e.target.files?.[0])}
          />
          <div className="flex h-11 w-11 items-center justify-center rounded-2xl border border-cyan-400/30 bg-cyan-500/10 text-cyan-300">
            <Upload className={`h-5 w-5 ${analyzing ? 'animate-bounce' : ''}`} />
          </div>
          <div className="mt-3 font-display text-sm font-semibold text-white">
            {analyzing ? 'Processing audio...' : 'Drop WAV, FLAC, or MP3 here'}
          </div>
          <p className="mt-1 max-w-xs text-[11px] text-slate-400">
            {backendStatus?.connected
              ? 'Runs live PyTorch XLS-R-300M inference on your connected GPU.'
              : 'Instant Web Audio waveform & FFT spectrum preview in your browser (connect local GPU for deepfake scoring).'}
          </p>
        </label>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-400/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Main Inspector Workspace */}
      {activeData && (
        <AnimatePresence mode="wait">
          <motion.div
            key={activeData.id + (activeData.title || '')}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.35 }}
            className="space-y-5"
          >
            {/* Verdict / Status Banner */}
            <div className="glass-panel flex flex-col gap-4 rounded-2xl p-5 md:flex-row md:items-center md:justify-between">
              <div className="flex items-start gap-3.5">
                <div
                  className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl border ${
                    !hasNeuralScores
                      ? 'border-cyan-400/30 bg-cyan-500/10 text-cyan-300'
                      : isFlagged
                      ? 'border-rose-400/35 bg-rose-500/15 text-rose-300'
                      : 'border-emerald-400/35 bg-emerald-500/15 text-emerald-300'
                  }`}
                >
                  {!hasNeuralScores ? (
                    <Activity className="h-6 w-6" />
                  ) : isFlagged ? (
                    <ShieldAlert className="h-6 w-6" />
                  ) : (
                    <ShieldCheck className="h-6 w-6" />
                  )}
                </div>
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="font-display text-lg font-bold text-white">
                      {activeData.title}
                    </h2>
                    <span className="rounded-full border border-slate-700 bg-obsidian-900 px-2.5 py-0.5 font-mono text-[10px] text-slate-300">
                      {activeData.dataset}
                    </span>
                  </div>
                  <p className="mt-0.5 text-xs text-slate-400">
                    {!hasNeuralScores ? (
                      'Waveform & spectrum decoded locally. Connect the live GPU server to run real XLS-R deepfake speech detection on this upload.'
                    ) : (
                      <>
                        <strong
                          className={
                            verdictLabel === 'AUTHENTIC SPEECH'
                              ? 'text-emerald-300'
                              : verdictLabel === 'DEEPFAKE DETECTED'
                              ? 'text-rose-300'
                              : 'text-amber-300'
                          }
                        >
                          {verdictLabel}
                        </strong>{' '}
                        · Utterance score:{' '}
                        <span className="font-mono font-semibold text-white">
                          {activeData.utterance_score_hybrid.toFixed(4)}
                        </span>{' '}
                        (thr{' '}
                        <span className="font-mono">
                          {activeData.utterance_threshold.toFixed(4)}
                        </span>
                        ) ·{' '}
                        <span className="font-mono">
                          {spoofFramePct.toFixed(1)}%
                        </span>{' '}
                        frames flagged
                        {activeData.analysis_seconds ? ` · GPU time ${activeData.analysis_seconds}s` : ''}
                        {activeData.source_shard && (
                          <span className="text-slate-500">
                            {' '}· raw shard {activeData.source_shard}
                          </span>
                        )}
                      </>
                    )}
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={togglePlay}
                  className="inline-flex items-center gap-2 rounded-xl bg-cyan-400 px-4 py-2 text-xs font-semibold text-obsidian-950 transition hover:bg-cyan-300"
                >
                  {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {isPlaying ? 'Pause' : 'Play Audio'}
                </button>
                {hasNeuralScores && (
                  <>
                    <button
                      onClick={exportJSON}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-obsidian-900 px-3 py-2 text-xs font-medium text-slate-200 hover:border-cyan-400/40"
                    >
                      <Download className="h-3.5 w-3.5" /> JSON
                    </button>
                    <button
                      onClick={exportCSV}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-obsidian-900 px-3 py-2 text-xs font-medium text-slate-200 hover:border-cyan-400/40"
                    >
                      <FileSpreadsheet className="h-3.5 w-3.5" /> CSV
                    </button>
                  </>
                )}
              </div>
            </div>

            {/* Waveform Scrubber + Live Spectrum */}
            <div className="grid gap-5 lg:grid-cols-12">
              <div className="glass-panel rounded-2xl p-5 lg:col-span-8">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-slate-200">
                    Interactive Signal Waveform (click to scrub)
                  </span>
                  <div className="flex items-center gap-3">
                    {hasNeuralScores && isPlaying && (
                      <span
                        className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-bold ${
                          currentFrameSpoofed
                            ? 'border-rose-400/50 bg-rose-500/15 text-rose-300'
                            : 'border-emerald-400/40 bg-emerald-500/12 text-emerald-300'
                        }`}
                      >
                        {currentFrameSpoofed ? `⚠ SPOOF (${currentFrameScore.toFixed(2)})` : `✓ REAL (${currentFrameScore.toFixed(2)})`}
                      </span>
                    )}
                    <span className="font-mono text-slate-400 tabular-nums">
                      {currentTime.toFixed(2)}s / {(duration || activeData.duration_s || 0).toFixed(2)}s
                    </span>
                  </div>
                </div>

                {/* Clickable waveform container */}
                <div
                  onClick={(e) => {
                    const rect = e.currentTarget.getBoundingClientRect();
                    const frac = (e.clientX - rect.left) / rect.width;
                    seekTo(frac * (duration || activeData.duration_s || 1));
                  }}
                  className="relative flex h-32 cursor-pointer items-center gap-[2px] overflow-hidden rounded-xl border border-slate-800 bg-obsidian-950/90 px-2"
                >
                  {/* Reference overlays */}
                  {(activeData.reference_regions || []).map((reg, i) => {
                    const left = (reg.start_s / activeData.duration_s) * 100;
                    const width = ((reg.end_s - reg.start_s) / activeData.duration_s) * 100;
                    return (
                      <div
                        key={`ref-${i}`}
                        style={{ left: `${left}%`, width: `${Math.max(0.5, width)}%` }}
                        className="pointer-events-none absolute inset-y-0 border-x border-amber-400/40 bg-amber-400/12"
                        title={`Reference spoof: ${reg.start_s}s–${reg.end_s}s`}
                      />
                    );
                  })}

                  {/* Envelope bars */}
                  {(activeData.waveform_envelope || []).map(([mn, mx], idx, arr) => {
                    const barPct = (idx / arr.length) * 100;
                    const amp = Math.max(0.05, Math.min(1, mx - mn));
                    const played = barPct <= progressPct;
                    const fScores = activeData.frame_scores_hybrid || [];
                    const fIdx = fScores.length ? Math.min(fScores.length - 1, Math.floor((idx / arr.length) * fScores.length)) : -1;
                    const isSpoofBar = fIdx >= 0 && fScores[fIdx] >= (activeData.frame_threshold ?? 0.5);
                    return (
                      <div
                        key={idx}
                        style={{ height: `${amp * 88}%` }}
                        className={`relative z-10 flex-1 rounded-full transition-colors ${
                          isSpoofBar
                            ? played ? 'bg-rose-400' : 'bg-rose-500/60'
                            : played ? 'bg-cyan-400' : 'bg-slate-600/75'
                        }`}
                      />
                    );
                  })}

                  {/* Playhead */}
                  <div
                    style={{ left: `${progressPct}%` }}
                    className="pointer-events-none absolute inset-y-0 z-20 w-0.5 bg-white shadow-[0_0_10px_#fff]"
                  />
                </div>

                {activeData.reference_regions?.length > 0 && (
                  <div className="mt-2.5 flex items-center gap-4 text-[11px] text-slate-400">
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-sm border border-amber-400/60 bg-amber-400/20" />
                      Ground-truth manipulated interval
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-sm bg-cyan-400" />
                      Playback position
                    </span>
                  </div>
                )}
              </div>

              {/* Live FFT */}
              <div className="glass-panel rounded-2xl p-5 lg:col-span-4">
                <div className="mb-3 flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                    <Radio className={`h-3.5 w-3.5 ${isPlaying ? 'text-cyan-400 animate-pulse' : 'text-slate-500'}`} />
                    Live Frequency Spectrum
                  </span>
                  <span className="font-mono text-[10px] text-slate-500">
                    {(activeData.sample_rate / 1000).toFixed(0)} kHz
                  </span>
                </div>
                <div className="h-32 overflow-hidden rounded-xl border border-slate-800 bg-obsidian-950/90 p-2">
                  <canvas ref={spectrumCanvasRef} className="h-full w-full" />
                </div>
                <p className="mt-2.5 text-[11px] text-slate-500">
                  Real-time Web Audio FFT analyzer synced to playback.
                </p>
              </div>
            </div>

            {/* Frame-level localization chart OR client acoustic telemetry */}
            {hasNeuralScores ? (
              <div className="grid gap-5 lg:grid-cols-12">
                <div className="glass-panel rounded-2xl p-5 lg:col-span-8">
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="font-display text-base font-semibold text-white">
                        20 ms Frame Manipulation Scores
                      </h3>
                      <p className="text-xs text-slate-400">
                        Raw uncalibrated model logits/scores (not probabilities)
                      </p>
                    </div>
                    {activeData.frame_scores_baseline?.length > 0 && (
                      <button
                        onClick={() => setShowBaseline((s) => !s)}
                        className={`rounded-lg border px-2.5 py-1 text-[11px] font-medium transition ${
                          showBaseline
                            ? 'border-slate-500 bg-slate-700/50 text-white'
                            : 'border-slate-800 text-slate-400'
                        }`}
                      >
                        {showBaseline ? 'Hide' : 'Show'} Log-Mel Baseline
                      </button>
                    )}
                  </div>
                  <div className="h-[250px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={timelineData} margin={{ top: 8, right: 12, left: -14, bottom: 2 }}>
                        <defs>
                          <linearGradient id="hybGrad" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="5%" stopColor="#22d3ee" stopOpacity={0.45} />
                            <stop offset="95%" stopColor="#22d3ee" stopOpacity={0.02} />
                          </linearGradient>
                        </defs>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" vertical={false} />
                        <XAxis dataKey="time" tick={{ fill: '#94a3b8', fontSize: 11 }} unit="s" />
                        <YAxis domain={[0, 1]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                        <Tooltip contentStyle={{ background: '#080c14', border: '1px solid #334155', borderRadius: 12, fontSize: 12 }} />
                        {(activeData.reference_regions || []).map((reg, i) => (
                          <ReferenceArea key={i} x1={reg.start_s} x2={reg.end_s} fill="#f59e0b" fillOpacity={0.14} />
                        ))}
                        <ReferenceLine
                          y={activeData.frame_threshold}
                          stroke="#fb7185"
                          strokeDasharray="4 4"
                          label={{ value: `thr ${activeData.frame_threshold.toFixed(2)}`, fill: '#fda4af', fontSize: 10, position: 'insideTopRight' }}
                        />
                        {showBaseline && (
                          <Area type="monotone" dataKey="baseline" name="Log-Mel Baseline" stroke="#64748b" strokeWidth={1.3} fill="none" dot={false} />
                        )}
                        <Area type="monotone" dataKey="hybrid" name="Complete Hybrid" stroke="#22d3ee" strokeWidth={2} fill="url(#hybGrad)" dot={false} />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Flagged Intervals List */}
                <div className="glass-panel rounded-2xl p-5 lg:col-span-4">
                  <h3 className="font-display text-base font-semibold text-white">
                    Flagged Intervals ({activeData.flagged_regions?.length || 0})
                  </h3>
                  <p className="mb-3 text-xs text-slate-400">
                    Exact contiguous runs ≥ locked threshold (click to jump & play)
                  </p>
                  <div className="max-h-[225px] space-y-2 overflow-y-auto pr-1">
                    {(activeData.flagged_regions || []).length === 0 ? (
                      <div className="rounded-xl border border-emerald-400/20 bg-emerald-500/8 p-4 text-center text-xs text-emerald-200">
                        No frames exceeded the locked partial-frame threshold.
                      </div>
                    ) : (
                      activeData.flagged_regions.map((r, idx) => (
                        <button
                          key={idx}
                          onClick={() => playSegment(r.start_s)}
                          className="flex w-full items-center justify-between rounded-xl border border-slate-800 bg-obsidian-900/75 px-3 py-2 text-xs transition hover:border-cyan-400/50 hover:bg-cyan-500/8"
                        >
                          <span className="flex items-center gap-2 font-mono text-slate-200">
                            <Play className="h-3 w-3 text-cyan-400" />
                            {r.start_s.toFixed(2)}s → {r.end_s.toFixed(2)}s
                          </span>
                          <span className="font-mono text-[11px] text-amber-300">
                            {(r.end_s - r.start_s).toFixed(2)}s
                          </span>
                        </button>
                      ))
                    )}
                  </div>
                </div>
              </div>
            ) : (
              <div className="space-y-5">
                <div className="glass-panel flex flex-col gap-4 rounded-2xl border border-amber-400/35 bg-amber-500/8 p-5 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <div className="text-xs font-bold uppercase tracking-wider text-amber-300">
                      Live Neural Detection Needed for Uploaded Files
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-slate-300">
                      This browser app does <strong>not</strong> fake deepfake predictions. To run the real frozen{' '}
                      <code className="rounded bg-slate-800 px-1 text-cyan-300">wav2vec2-xls-r-300m</code> detector on{' '}
                      <strong>{activeData.title}</strong>, double-click{' '}
                      <code className="rounded bg-slate-800 px-1 text-cyan-300">Run_Analyzer_Public.cmd</code>{' '}
                      in <code className="rounded bg-slate-800 px-1 text-slate-200">C:\4-2-SEMPROJECT</code> (and for Vercel, tunnel port 8765 with Cloudflare/ngrok), then connect it here.
                    </p>
                  </div>
                  <button
                    onClick={onOpenBackend}
                    className="inline-flex shrink-0 items-center gap-2 self-start rounded-xl bg-amber-400 px-4 py-2.5 text-xs font-bold text-obsidian-950 transition hover:bg-amber-300"
                  >
                    <Server className="h-3.5 w-3.5" />
                    Connect Detection Server
                  </button>
                </div>

                <div className="glass-panel rounded-2xl p-5">
                  <div className="mb-4 flex items-center gap-2">
                    <Sparkles className="h-4 w-4 text-cyan-400" />
                    <h3 className="font-display text-base font-semibold text-white">
                      Client-Side Acoustic Signal Telemetry
                    </h3>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    {[
                      { k: 'RMS Energy', v: `${activeData.acoustic_stats.rms_db.toFixed(1)} dBFS` },
                      { k: 'Peak Amplitude', v: `${activeData.acoustic_stats.peak_db.toFixed(1)} dBFS` },
                      { k: 'Crest Factor', v: `${activeData.acoustic_stats.crest_db.toFixed(1)} dB` },
                      { k: 'Zero-Crossing Rate', v: `${activeData.acoustic_stats.zcr_rate} /s` },
                    ].map((item) => (
                      <div key={item.k} className="rounded-xl border border-slate-800 bg-obsidian-900/75 p-4">
                        <div className="text-[11px] uppercase tracking-wider text-slate-400">{item.k}</div>
                        <div className="mt-1 font-mono text-xl font-semibold text-white">{item.v}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </motion.div>
        </AnimatePresence>
      )}
    </div>
  );
}
