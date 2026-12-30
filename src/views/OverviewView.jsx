import React from 'react';
import { motion } from 'framer-motion';
import {
  ArrowRight,
  AudioLines,
  BarChart3,
  Layers,
  Cpu,
  ShieldCheck,
  Sparkles,
  Globe2,
  AlertTriangle,
} from 'lucide-react';
import AmbientWaveformCanvas from '../components/AmbientWaveformCanvas.jsx';
import AnimatedCounter from '../components/AnimatedCounter.jsx';
import DetectionShowcase from '../components/DetectionShowcase.jsx';
import metrics from '../data/metrics.json';

const fadeUp = {
  hidden: { opacity: 0, y: 18 },
  show: (i = 0) => ({
    opacity: 1,
    y: 0,
    transition: { duration: 0.55, delay: i * 0.08, ease: [0.22, 1, 0.36, 1] },
  }),
};

export default function OverviewView({ onNavigate, backendConnected }) {
  const hqStats = metrics.phase10c.hq_internal.test_mean_sample_std;
  const psStats = metrics.phase10c.partialspoof_external.test_mean_sample_std;
  const totalClips = metrics.meta.hq_test_clips + metrics.meta.ps_test_clips;

  const kpis = [
    {
      label: 'Total Test Recordings',
      value: totalClips,
      decimals: 0,
      suffix: '',
      sub: '9,620 HQ-MPSD · 71,237 PartialSpoof',
      accent: 'from-cyan-400 to-blue-500',
    },
    {
      label: 'HQ-MPSD Utterance AUC',
      value: hqStats.complete_refined.utterance_auc.mean * 100,
      decimals: 2,
      suffix: '%',
      sub: `Complete Hybrid · 3-seed SD ±${(hqStats.complete_refined.utterance_auc.sample_std * 100).toFixed(2)}%`,
      accent: 'from-blue-400 to-indigo-500',
    },
    {
      label: 'External PartialSpoof AUC',
      value: psStats.xlsr_only_control.utterance_auc.mean * 100,
      decimals: 2,
      suffix: '%',
      sub: `XLS-R Control · Hybrid ${(psStats.complete_refined.utterance_auc.mean * 100).toFixed(2)}%`,
      accent: 'from-teal-400 to-emerald-400',
    },
    {
      label: 'HQ-MPSD Utterance EER',
      value: hqStats.complete_refined.utterance_eer.mean * 100,
      decimals: 2,
      suffix: '%',
      sub: `Log-Mel baseline: ${(hqStats.logmel_baseline.utterance_eer.mean * 100).toFixed(2)}%`,
      accent: 'from-sky-400 to-cyan-300',
    },
  ];

  const modules = [
    {
      id: 'analyzer',
      title: 'Analyzer Studio',
      desc: 'Inspect real dataset clips with 20 ms frame localization, live Web Audio spectrum playback, JSON/CSV export, or plug in your local GPU server.',
      icon: AudioLines,
      badge: 'Interactive',
      color: 'text-cyan-300 border-cyan-400/25 bg-cyan-500/10',
    },
    {
      id: 'benchmarks',
      title: 'Phase 10C Benchmarks',
      desc: 'Compare Log-Mel TCN, Complete Hybrid, and XLS-R-Only Control across 3 random seeds with paired differences on both datasets.',
      icon: BarChart3,
      badge: '3-Seed Mean ± SD',
      color: 'text-blue-300 border-blue-400/25 bg-blue-500/10',
    },
    {
      id: 'ablations',
      title: 'Ablations & Languages',
      desc: 'Explore all 5 Phase 8 ablations, EN/DE/ES per-language breakdowns, and locked-threshold utterance confusion matrices.',
      icon: Layers,
      badge: '7 Models',
      color: 'text-teal-300 border-teal-400/25 bg-teal-500/10',
    },
    {
      id: 'architecture',
      title: 'Architecture & Vault',
      desc: 'Click through the live animated signal pipeline from 16 kHz audio to GRL language heads, plus SHA-256 hashes & limitations.',
      icon: Cpu,
      badge: 'Reproducible',
      color: 'text-indigo-300 border-indigo-400/25 bg-indigo-500/10',
    },
  ];

  return (
    <div className="space-y-8 pb-12">
      {/* HERO */}
      <motion.section
        initial={{ opacity: 0, y: 14 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.65, ease: [0.22, 1, 0.36, 1] }}
        className="glass-panel relative overflow-hidden rounded-3xl px-6 py-8 sm:px-10 sm:py-10"
      >
        <div className="bg-grid-subtle pointer-events-none absolute inset-0 opacity-60" />
        <div className="pointer-events-none absolute inset-x-0 bottom-0 h-56 opacity-90 sm:h-64">
          <AmbientWaveformCanvas />
        </div>
        <div className="pointer-events-none absolute inset-x-0 bottom-0 h-44 bg-gradient-to-t from-obsidian-950/80 via-transparent to-transparent" />

        <div className="relative z-10 max-w-3xl">
          <div className="mb-5 inline-flex flex-wrap items-center gap-2 rounded-full border border-cyan-400/25 bg-cyan-500/10 px-3.5 py-1 text-[11px] font-medium text-cyan-200">
            <Sparkles className="h-3.5 w-3.5 text-cyan-300" />
            <span>Multilingual Speech Forensics · Phases 1–10C Complete</span>
            <span className="h-1 w-1 rounded-full bg-cyan-400/70" />
            <span className={backendConnected ? 'text-emerald-300' : 'text-slate-300'}>
              {backendConnected ? 'GPU Server Online' : 'Vercel-Ready Console'}
            </span>
          </div>

          <h1 className="font-display text-3xl font-bold leading-[1.08] tracking-tight text-white sm:text-5xl">
            Detect & localize{' '}
            <span className="text-gradient">partial-spoof deepfakes</span> at 20 ms resolution.
          </h1>

          <p className="mt-4 max-w-2xl text-sm leading-relaxed text-slate-300 sm:text-base">
            An interactive research console evaluating a frozen{' '}
            <span className="font-mono text-cyan-300">wav2vec2-xls-r-300m</span> adaptive hybrid
            against a matched XLS-R-only control and Log-Mel TCN baseline across{' '}
            <span className="font-semibold text-white">English, German & Spanish</span> HQ-MPSD
            and cross-dataset <span className="font-semibold text-white">PartialSpoof</span>.
          </p>

          <div className="mt-7 flex flex-wrap items-center gap-3">
            <button
              onClick={() => onNavigate('analyzer')}
              className="group inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-400 to-blue-500 px-5 py-3 text-sm font-semibold text-obsidian-950 shadow-glow transition hover:brightness-110"
            >
              Upload & Full Analyzer Studio
              <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
            </button>
            <button
              onClick={() => onNavigate('benchmarks')}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-obsidian-900/75 px-5 py-3 text-sm font-medium text-slate-200 backdrop-blur-sm transition hover:border-cyan-400/40 hover:text-white"
            >
              Explore Phase 10C Results
            </button>
          </div>
        </div>
      </motion.section>

      {/* LIVE DEEPFAKE DETECTION SHOWCASE — FRONT & CENTER */}
      <DetectionShowcase onOpenStudio={() => onNavigate('analyzer')} />

      {/* KPI STRIP */}
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {kpis.map((kpi, i) => (
          <motion.div
            key={kpi.label}
            variants={fadeUp}
            initial="hidden"
            animate="show"
            custom={i}
            className="glass-panel glass-panel-hover relative overflow-hidden rounded-2xl p-5"
          >
            <div className={`mb-4 h-1 w-12 rounded-full bg-gradient-to-r ${kpi.accent}`} />
            <div className="text-xs font-medium uppercase tracking-wider text-slate-400">
              {kpi.label}
            </div>
            <div className="mt-1.5 font-display text-3xl font-bold tracking-tight text-white">
              <AnimatedCounter value={kpi.value} decimals={kpi.decimals} suffix={kpi.suffix} />
            </div>
            <div className="mt-2 text-xs text-slate-400">{kpi.sub}</div>
          </motion.div>
        ))}
      </section>

      {/* HONEST RESEARCH HIGHLIGHT */}
      <motion.section
        variants={fadeUp}
        initial="hidden"
        animate="show"
        custom={4}
        className="glass-panel rounded-2xl border-l-4 border-l-amber-400/80 p-5 sm:p-6"
      >
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-amber-400/30 bg-amber-500/10 text-amber-300">
              <AlertTriangle className="h-4.5 w-4.5" />
            </div>
            <div>
              <h2 className="font-display text-base font-semibold text-white">
                Key Empirical Finding — In-Domain vs. Cross-Dataset Tradeoff
              </h2>
              <p className="mt-1 text-sm leading-relaxed text-slate-300">
                Both XLS-R models outperform the Log-Mel baseline massively on PartialSpoof
                (~95–96% vs. 49.8% AUC). While the <strong className="text-cyan-300">Complete Refined Hybrid</strong>{' '}
                edges out the control in-domain on HQ-MPSD (+1.32% Partial F1, +1.22% AP), the simpler{' '}
                <strong className="text-teal-300">XLS-R-Only Control</strong> beats it on external
                PartialSpoof ranking metrics (+1.01% AUC, −1.07% EER, +3.59% Partial AP, +2.24% Macro IoU).
              </p>
            </div>
          </div>
          <button
            onClick={() => onNavigate('benchmarks')}
            className="shrink-0 self-start rounded-lg border border-amber-400/30 bg-amber-500/10 px-3.5 py-2 text-xs font-medium text-amber-200 transition hover:bg-amber-500/20"
          >
            Inspect Paired Diffs →
          </button>
        </div>
      </motion.section>

      {/* MODULE GRID */}
      <section className="grid gap-4 md:grid-cols-2">
        {modules.map((m, i) => {
          const Icon = m.icon;
          return (
            <motion.button
              key={m.id}
              variants={fadeUp}
              initial="hidden"
              animate="show"
              custom={i + 5}
              whileHover={{ y: -3 }}
              onClick={() => onNavigate(m.id)}
              className="glass-panel glass-panel-hover group flex flex-col items-start rounded-2xl p-6 text-left"
            >
              <div className="flex w-full items-center justify-between gap-3">
                <div className={`flex h-11 w-11 items-center justify-center rounded-xl border ${m.color}`}>
                  <Icon className="h-5 w-5" />
                </div>
                <span className="rounded-full border border-slate-700/80 bg-obsidian-900 px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider text-slate-300">
                  {m.badge}
                </span>
              </div>
              <h3 className="mt-4 font-display text-lg font-semibold text-white transition group-hover:text-cyan-200">
                {m.title}
              </h3>
              <p className="mt-1.5 text-sm leading-relaxed text-slate-400">{m.desc}</p>
              <div className="mt-4 inline-flex items-center gap-1.5 text-xs font-semibold text-cyan-400">
                Open module
                <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-1" />
              </div>
            </motion.button>
          );
        })}
      </section>

      {/* TRUST STRIP */}
      <section className="grid gap-3 rounded-2xl border border-slate-800/80 bg-obsidian-900/50 p-4 text-xs text-slate-400 sm:grid-cols-3">
        <div className="flex items-center gap-2.5">
          <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-400" />
          <span>Locked HQ-validation thresholds — zero test-set tuning</span>
        </div>
        <div className="flex items-center gap-2.5">
          <Globe2 className="h-4 w-4 shrink-0 text-cyan-400" />
          <span>3 languages (EN / DE / ES) + cross-dataset PartialSpoof</span>
        </div>
        <div className="flex items-center gap-2.5">
          <Cpu className="h-4 w-4 shrink-0 text-blue-400" />
          <span>Verified SHA-256 checkpoints & pinned XLS-R revision</span>
        </div>
      </section>
    </div>
  );
}
