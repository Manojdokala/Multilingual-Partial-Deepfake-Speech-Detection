import React, { useEffect, useMemo, useRef, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Play,
  Pause,
  ScanLine,
  ShieldCheck,
  ShieldAlert,
  AlertTriangle,
  ArrowRight,
  Volume2,
  Upload,
} from 'lucide-react';
import examplesData from '../data/examples.json';

function getClipVerdict(clip) {
  const flagged = clip.utterance_score_hybrid >= clip.utterance_threshold;
  const fCount = clip.frame_scores_hybrid.length;
  const spoofFrames = clip.frame_scores_hybrid.filter((s) => s >= clip.frame_threshold).length;
  const spoofPct = fCount ? (spoofFrames / fCount) * 100 : 0;

  if (!flagged && spoofPct < 5) {
    return {
      key: 'real',
      label: 'AUTHENTIC SPEECH',
      sub: 'No manipulated segments detected',
      color: 'emerald',
      stroke: '#34d399',
      badge: 'border-emerald-400/40 bg-emerald-500/15 text-emerald-300',
      glow: 'shadow-[0_0_50px_-14px_rgba(16,185,129,0.45)]',
      icon: ShieldCheck,
      spoofPct,
    };
  }
  if (spoofPct >= 72 || clip.category === 'full_fake') {
    return {
      key: 'full_fake',
      label: 'DEEPFAKE DETECTED',
      sub: 'Majority of utterance flagged as synthetic',
      color: 'rose',
      stroke: '#fb7185',
      badge: 'border-rose-400/40 bg-rose-500/15 text-rose-300',
      glow: 'shadow-[0_0_50px_-14px_rgba(244,63,94,0.48)]',
      icon: ShieldAlert,
      spoofPct,
    };
  }
  return {
    key: 'partial',
    label: 'PARTIAL SPOOF DETECTED',
    sub: `${clip.flagged_regions.length} manipulated segment${clip.flagged_regions.length === 1 ? '' : 's'} localized`,
    color: 'amber',
    stroke: '#fbbf24',
    badge: 'border-amber-400/40 bg-amber-500/15 text-amber-300',
    glow: 'shadow-[0_0_50px_-14px_rgba(245,158,11,0.45)]',
    icon: AlertTriangle,
    spoofPct,
  };
}

export default function DetectionShowcase({ onOpenStudio }) {
  const [activeId, setActiveId] = useState(
    examplesData.find((e) => e.id === 'ps_partial_clear')?.id || examplesData[0]?.id
  );
  const [scanning, setScanning] = useState(false);
  const [scanned, setScanned] = useState(true);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const audioRef = useRef(null);

  const clip = useMemo(
    () => examplesData.find((e) => e.id === activeId) || examplesData[0],
    [activeId]
  );

  const verdict = useMemo(() => getClipVerdict(clip), [clip]);
  const VerdictIcon = verdict.icon;

  // Live 20 ms frame readout while playing
  const currentFrameIdx = Math.min(
    Math.max(0, Math.floor(currentTime / 0.02)),
    Math.max(0, clip.frame_scores_hybrid.length - 1)
  );
  const currentFrameScore = clip.frame_scores_hybrid[currentFrameIdx] ?? 0;
  const currentFrameSpoofed = currentFrameScore >= clip.frame_threshold;
  const progressPct = duration > 0 ? Math.min(100, (currentTime / duration) * 100) : 0;

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(clip.duration_s);
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
  }, [clip.id, clip.duration_s]);

  const runScan = (targetId = activeId) => {
    setActiveId(targetId);
    setScanned(false);
    setScanning(true);
    setTimeout(() => {
      setScanning(false);
      setScanned(true);
    }, 1050);
  };

  const togglePlay = async () => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      await el.play().catch(() => {});
      setIsPlaying(true);
    } else {
      el.pause();
      setIsPlaying(false);
    }
  };

  const seekTo = (t) => {
    const el = audioRef.current;
    if (!el) return;
    const clamped = Math.max(0, Math.min(duration || clip.duration_s, t));
    el.currentTime = clamped;
    setCurrentTime(clamped);
  };

  const ringRadius = 46;
  const ringCirc = 2 * Math.PI * ringRadius;
  const scorePct = Math.max(0, Math.min(100, clip.utterance_score_hybrid * 100));
  const ringOffset = ringCirc * (1 - scorePct / 100);

  return (
    <section
      className={`glass-panel relative overflow-hidden rounded-3xl p-5 sm:p-7 transition-shadow duration-500 ${
        scanned ? verdict.glow : ''
      }`}
    >
      <audio
        ref={audioRef}
        src={clip.audio_url}
        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || clip.duration_s)}
        onEnded={() => setIsPlaying(false)}
        className="hidden"
      />

      {/* Top Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.2em] text-cyan-400">
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-cyan-400 opacity-75" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-cyan-400" />
            </span>
            Live Deepfake Detection Showcase
          </div>
          <h2 className="mt-1 font-display text-xl font-bold text-white sm:text-2xl">
            Pick a speech sample & watch the detector scan frame by frame
          </h2>
        </div>

        <button
          onClick={onOpenStudio}
          className="inline-flex items-center gap-1.5 self-start rounded-xl border border-slate-700 bg-obsidian-900/80 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-cyan-400/50 hover:text-cyan-200"
        >
          <Upload className="h-3.5 w-3.5 text-cyan-400" />
          Upload Your Audio
        </button>
      </div>

      {/* Quick-Pick Sample Pills */}
      <div className="mt-5 grid gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
        {examplesData.map((ex) => {
          const v = getClipVerdict(ex);
          const isSelected = ex.id === clip.id;
          const dotColor =
            v.key === 'real'
              ? 'bg-emerald-400'
              : v.key === 'full_fake'
              ? 'bg-rose-400'
              : 'bg-amber-400';
          return (
            <button
              key={ex.id}
              onClick={() => runScan(ex.id)}
              className={`group rounded-2xl border p-3 text-left transition-all ${
                isSelected
                  ? 'border-cyan-400/70 bg-obsidian-800/95 ring-1 ring-cyan-400/30'
                  : 'border-slate-800 bg-obsidian-900/65 hover:border-slate-600'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-300">
                  <span className={`h-2 w-2 rounded-full ${dotColor}`} />
                  {v.key === 'real' ? 'Genuine' : v.key === 'full_fake' ? 'Full Fake' : 'Partial'}
                </span>
                <span className="font-mono text-[10px] text-slate-500">
                  {ex.language.slice(0, 2).toUpperCase()}
                </span>
              </div>
              <div className="mt-1 truncate text-xs font-semibold text-white">
                {ex.title}
              </div>
              <div className="mt-0.5 flex items-center justify-between font-mono text-[10px] text-slate-400">
                <span>{ex.dataset}</span>
                <span>{ex.duration_s.toFixed(1)}s</span>
              </div>
            </button>
          );
        })}
      </div>

      {/* Main Verdict + Live Scanner Workspace */}
      <div className="mt-5 grid gap-5 lg:grid-cols-12">
        {/* LEFT: Giant Animated Verdict Meter */}
        <div className="flex flex-col justify-between rounded-2xl border border-slate-800/90 bg-obsidian-950/85 p-5 lg:col-span-4">
          <AnimatePresence mode="wait">
            {scanning ? (
              <motion.div
                key="scanning"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="flex flex-1 flex-col items-center justify-center py-8 text-center"
              >
                <div className="relative flex h-24 w-24 items-center justify-center">
                  <div className="absolute inset-0 animate-spin rounded-full border-2 border-cyan-500/20 border-t-cyan-400" />
                  <ScanLine className="h-8 w-8 animate-pulse text-cyan-300" />
                </div>
                <div className="mt-4 font-display text-sm font-semibold text-cyan-200">
                  Scanning {clip.frame_scores_hybrid.length} frames (20 ms)…
                </div>
                <div className="mt-1 font-mono text-[11px] text-slate-500">
                  Applying locked HQ-validation thresholds
                </div>
              </motion.div>
            ) : (
              <motion.div
                key={`verdict-${clip.id}`}
                initial={{ opacity: 0, scale: 0.96 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ duration: 0.35 }}
                className="flex flex-col items-center text-center"
              >
                {/* Radial Gauge */}
                <div className="relative flex h-28 w-28 items-center justify-center">
                  <svg viewBox="0 0 112 112" className="h-full w-full -rotate-90">
                    <circle
                      cx="56"
                      cy="56"
                      r={ringRadius}
                      fill="none"
                      stroke="rgba(148,163,184,0.14)"
                      strokeWidth="9"
                    />
                    <motion.circle
                      cx="56"
                      cy="56"
                      r={ringRadius}
                      fill="none"
                      stroke={verdict.stroke}
                      strokeWidth="9"
                      strokeLinecap="round"
                      strokeDasharray={ringCirc}
                      initial={{ strokeDashoffset: ringCirc }}
                      animate={{ strokeDashoffset: ringOffset }}
                      transition={{ duration: 0.85, ease: [0.22, 1, 0.36, 1] }}
                    />
                  </svg>
                  <div className="absolute inset-0 flex flex-col items-center justify-center">
                    <VerdictIcon
                      className={`h-5 w-5 ${
                        verdict.key === 'real'
                          ? 'text-emerald-400'
                          : verdict.key === 'full_fake'
                          ? 'text-rose-400'
                          : 'text-amber-400'
                      }`}
                    />
                    <span className="mt-0.5 font-mono text-lg font-bold text-white tabular-nums">
                      {clip.utterance_score_hybrid.toFixed(3)}
                    </span>
                    <span className="text-[9px] uppercase tracking-wider text-slate-400">
                      Spoof Score
                    </span>
                  </div>
                </div>

                {/* Bold Verdict Badge */}
                <div
                  className={`mt-3 inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1 text-xs font-bold tracking-wide ${verdict.badge}`}
                >
                  {verdict.label}
                </div>
                <p className="mt-1.5 text-xs text-slate-400">{verdict.sub}</p>

                {/* Model vs Baseline Comparison Pill */}
                <div className="mt-4 w-full space-y-2 rounded-xl border border-slate-800/80 bg-obsidian-900/75 p-3 text-left text-[11px]">
                  <div className="flex items-center justify-between">
                    <span className="text-slate-400">Complete Hybrid (ours)</span>
                    <span className="font-mono font-semibold text-white">
                      {clip.utterance_score_hybrid.toFixed(4)}
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-slate-400">Log-Mel Baseline</span>
                    <span className="font-mono text-slate-300">
                      {clip.utterance_score_baseline.toFixed(4)}
                    </span>
                  </div>
                  <div className="flex items-center justify-between border-t border-slate-800 pt-1.5">
                    <span className="text-slate-500">Locked Threshold</span>
                    <span className="font-mono text-cyan-300">
                      {clip.utterance_threshold.toFixed(4)}
                    </span>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          <button
            onClick={() => runScan(clip.id)}
            disabled={scanning}
            className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-400 to-blue-500 px-4 py-2.5 text-xs font-bold text-obsidian-950 transition hover:brightness-110 disabled:opacity-60"
          >
            <ScanLine className="h-4 w-4" />
            {scanning ? 'Scanning…' : 'Re-Run Deepfake Scan'}
          </button>
        </div>

        {/* RIGHT: Interactive Waveform Scanner + Live Frame Alert */}
        <div className="flex flex-col justify-between rounded-2xl border border-slate-800/90 bg-obsidian-950/85 p-5 lg:col-span-8">
          {/* Live Real-Time Detection Alert Strip */}
          <div
            className={`mb-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border px-4 py-2.5 transition-colors duration-200 ${
              isPlaying && currentFrameSpoofed
                ? 'border-rose-400/50 bg-rose-500/15 text-rose-200'
                : isPlaying
                ? 'border-emerald-400/40 bg-emerald-500/12 text-emerald-200'
                : 'border-slate-800 bg-obsidian-900/70 text-slate-300'
            }`}
          >
            <div className="flex items-center gap-2 text-xs font-semibold">
              <Volume2 className={`h-4 w-4 ${isPlaying ? 'animate-pulse' : 'text-slate-400'}`} />
              {!isPlaying ? (
                <span>Press Play to monitor live frame-by-frame detection</span>
              ) : currentFrameSpoofed ? (
                <span>
                  ⚠ MANIPULATED SEGMENT DETECTED · {currentTime.toFixed(2)}s
                </span>
              ) : (
                <span>✓ GENUINE SPEECH SEGMENT · {currentTime.toFixed(2)}s</span>
              )}
            </div>
            <div className="font-mono text-xs tabular-nums">
              Frame score:{' '}
              <span className={currentFrameSpoofed ? 'font-bold text-rose-300' : 'text-emerald-300'}>
                {currentFrameScore.toFixed(3)}
              </span>{' '}
              <span className="text-slate-500">/ thr {clip.frame_threshold.toFixed(2)}</span>
            </div>
          </div>

          {/* Color-coded Waveform + Laser Sweep */}
          <div
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              seekTo(((e.clientX - rect.left) / rect.width) * (duration || clip.duration_s));
            }}
            className="relative flex h-36 cursor-pointer items-center gap-[2px] overflow-hidden rounded-2xl border border-slate-800 bg-[#05080f] px-3"
          >
            {/* Scanning Laser Overlay */}
            {scanning && (
              <motion.div
                initial={{ left: '-8%' }}
                animate={{ left: '104%' }}
                transition={{ duration: 1.0, ease: 'easeInOut' }}
                className="pointer-events-none absolute inset-y-0 z-30 w-16 bg-gradient-to-r from-transparent via-cyan-400/50 to-transparent"
              >
                <div className="h-full w-0.5 bg-cyan-300 shadow-[0_0_24px_#22d3ee]" />
              </motion.div>
            )}

            {/* Colored Waveform Bars mapped directly to real 20 ms frame score */}
            {clip.waveform_envelope.map(([mn, mx], idx, arr) => {
              const fIdx = Math.min(
                clip.frame_scores_hybrid.length - 1,
                Math.floor((idx / arr.length) * clip.frame_scores_hybrid.length)
              );
              const fScore = clip.frame_scores_hybrid[fIdx] ?? 0;
              const isSpoofBar = scanned && fScore >= clip.frame_threshold;
              const barPct = (idx / arr.length) * 100;
              const played = barPct <= progressPct;
              const amp = Math.max(0.06, Math.min(1, mx - mn));
              const cls = scanning
                ? 'bg-cyan-500/45'
                : isSpoofBar
                ? played
                  ? 'bg-rose-400 shadow-[0_0_8px_rgba(251,113,133,0.65)]'
                  : 'bg-rose-500/65'
                : played
                ? 'bg-emerald-400'
                : 'bg-slate-600/75';
              return (
                <div
                  key={idx}
                  style={{ height: `${amp * 86}%` }}
                  className={`relative z-10 flex-1 rounded-full transition-colors duration-200 ${cls}`}
                />
              );
            })}

            {/* Playhead */}
            <div
              style={{ left: `${progressPct}%` }}
              className="pointer-events-none absolute inset-y-0 z-20 w-0.5 bg-white shadow-[0_0_12px_#fff]"
            />
          </div>

          {/* Legend & Mini Bar Timeline */}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-3 text-[11px] text-slate-400">
            <div className="flex flex-wrap items-center gap-4">
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-emerald-400" />
                Clean speech (&lt; {clip.frame_threshold.toFixed(2)})
              </span>
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-rose-400" />
                Flagged spoof frame (≥ {clip.frame_threshold.toFixed(2)})
              </span>
              <span className="font-mono text-slate-500">
                {verdict.spoofPct.toFixed(1)}% of frames flagged
              </span>
            </div>
            <span className="font-mono text-slate-400 tabular-nums">
              {currentTime.toFixed(2)}s / {(duration || clip.duration_s).toFixed(2)}s
            </span>
          </div>

          {/* Playback Controls + Footer Note */}
          <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80 pt-4">
            <div className="flex flex-wrap items-center gap-2.5">
              <button
                onClick={togglePlay}
                className="inline-flex items-center gap-2 rounded-xl bg-white px-5 py-2.5 text-xs font-bold text-obsidian-950 transition hover:bg-cyan-200"
              >
                {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
                {isPlaying ? 'Pause Playback' : 'Play & Watch Live'}
              </button>
              <button
                onClick={onOpenStudio}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 px-3.5 py-2.5 text-xs font-medium text-slate-200 transition hover:border-cyan-400/50 hover:text-cyan-200"
              >
                Open Full Studio
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
            <span className="font-mono text-[10px] text-slate-500">
              Verified shard: {clip.source_shard} · raw uncalibrated scores
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}
