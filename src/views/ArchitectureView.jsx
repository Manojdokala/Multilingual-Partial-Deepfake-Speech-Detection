import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Cpu,
  ShieldCheck,
  AlertCircle,
  Copy,
  Check,
  ChevronRight,
} from 'lucide-react';
import metrics from '../data/metrics.json';

const STAGES = [
  {
    id: 'audio',
    title: '16 kHz Speech Frontend',
    shape: '[B, T_samples]',
    tag: 'Input',
    desc: 'Whole-utterance mono audio at 16 kHz with exact 20 ms hop (320 samples) and 400-sample receptive field alignment.',
    details: [
      'Sample rate: 16,000 Hz (mono float32)',
      'Frame hop: 320 samples (20 ms)',
      'Aligned padding prevents frame drift across HQ-MPSD & PartialSpoof',
    ],
  },
  {
    id: 'xlsr',
    title: 'Frozen XLS-R-300M Encoder',
    shape: '[B, T, 1024]',
    tag: 'Backbone',
    desc: 'Pretrained multilingual self-supervised speech representation (facebook/wav2vec2-xls-r-300m, pinned revision, float16 cached).',
    details: [
      `Revision: ${metrics.meta.encoder_revision.slice(0, 12)}…`,
      'Frozen weights — zero encoder fine-tuning',
      'Shared across both Hybrid & XLS-R-Only Control',
    ],
  },
  {
    id: 'mel',
    title: 'Log-Mel + Acoustic Descriptors',
    shape: '[B, T, F_mel + 3]',
    tag: 'Spectral',
    desc: 'Hand-crafted spectral branch and 3 acoustic frame descriptors fused alongside XLS-R to capture vocoder and boundary cues.',
    details: [
      'Disabled (zeroed/frozen) in Phase 10A/B/C XLS-R-Only Control',
      'Isolated in Phase 7/8 no_acoustic_descriptors ablation',
      'Fixed equal fusion tested in fixed_fusion ablation',
    ],
  },
  {
    id: 'fusion',
    title: 'Adaptive Fusion & Temporal Gate',
    shape: '[B, T, D]',
    tag: 'Core',
    desc: 'Learned frame-wise fusion gate combines SSL & spectral branches, followed by multi-scale temporal context gating.',
    details: [
      'Trained for 5 epochs, batch 2, grad accum 4',
      'AdamW (lr = 3e-4, weight decay = 1e-4)',
      'Model selection strictly by validation partial-frame AP',
    ],
  },
  {
    id: 'heads',
    title: 'Multi-Task Output Heads',
    shape: 'Frame + Utt + Lang',
    tag: 'Output',
    desc: 'Simultaneous 20 ms frame manipulation head, utterance-level spoof head, and GRL language-adversarial branch.',
    details: [
      'Objective: BCE + Dice localization loss + utterance + GRL language loss',
      'Thresholds locked strictly on HQ-MPSD validation',
      'Zero test-set threshold optimization',
    ],
  },
];

const LIMITATIONS = [
  'HQ-MPSD numeric annotation codes (0 bona fide, 1 spoof, 2 masked) are empirically corroborated but not yet author-confirmed.',
  'English HQ-MPSD subset lacks frame-level partial-spoof annotations — partial localization metrics on HQ cover German & Spanish only.',
  'Phase 10C evaluated on the same test splits already observed in Phase 8 (reported transparently as a fixed follow-up comparison).',
  'Sample SD across 3 seeds quantifies initialization/order variance on fixed splits, not statistical confidence intervals.',
  'Raw model scores are uncalibrated — not forensic probabilities or proof of authenticity.',
];

export default function ArchitectureView() {
  const [activeStage, setActiveStage] = useState(STAGES[1]);
  const [copiedHash, setCopiedHash] = useState('');

  const copyText = async (key, text) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedHash(key);
      setTimeout(() => setCopiedHash(''), 1400);
    } catch {
      // ignore clipboard errors
    }
  };

  const hashRows = [
    { label: 'Phase 8 Plan Fingerprint', value: metrics.meta.phase8_plan_fingerprint },
    { label: 'Phase 10C Plan Fingerprint', value: metrics.meta.phase10c_plan_fingerprint },
    { label: 'XLS-R Revision', value: metrics.meta.encoder_revision },
    { label: 'complete_refined (seed 42)', value: metrics.meta.checkpoint_hashes_phase8.complete_refined },
    { label: 'xlsr_only_control (seed 42)', value: metrics.meta.checkpoint_hashes_phase10c.xlsr_only_control_seed42 },
    { label: 'complete_refined (seed 43)', value: metrics.meta.checkpoint_hashes_phase10c.complete_refined_seed43 },
    { label: 'complete_refined (seed 44)', value: metrics.meta.checkpoint_hashes_phase10c.complete_refined_seed44 },
  ];

  return (
    <div className="space-y-6 pb-12">
      <div>
        <div className="text-xs font-semibold uppercase tracking-[0.2em] text-indigo-400">
          System Design & Reproducibility Vault
        </div>
        <h1 className="mt-1 font-display text-2xl font-bold text-white sm:text-3xl">
          Architecture & Integrity
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Click any stage in the pipeline below to inspect shapes, training protocol, and verified hashes.
        </p>
      </div>

      {/* Interactive animated pipeline */}
      <div className="glass-panel rounded-2xl p-6">
        <div className="mb-5 flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-display text-base font-semibold text-white">
            AdaptiveHybrid Signal Pipeline
          </h2>
          <span className="font-mono text-[11px] text-cyan-300">
            Click a node to inspect
          </span>
        </div>

        <div className="flex flex-col items-stretch gap-3 lg:flex-row lg:items-center">
          {STAGES.map((stage, idx) => {
            const active = activeStage.id === stage.id;
            return (
              <React.Fragment key={stage.id}>
                <motion.button
                  whileHover={{ y: -3 }}
                  onClick={() => setActiveStage(stage)}
                  className={`relative flex-1 rounded-2xl border p-4 text-left transition-all ${
                    active
                      ? 'border-cyan-400/70 bg-gradient-to-br from-cyan-500/20 to-blue-500/12 shadow-glow'
                      : 'border-slate-800 bg-obsidian-900/75 hover:border-slate-600'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="rounded-full bg-slate-800/90 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
                      {stage.tag}
                    </span>
                    <span className="font-mono text-[10px] text-slate-500">0{idx + 1}</span>
                  </div>
                  <div className="mt-2.5 font-display text-sm font-semibold text-white leading-snug">
                    {stage.title}
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-slate-400">{stage.shape}</div>
                </motion.button>
                {idx < STAGES.length - 1 && (
                  <div className="hidden items-center justify-center lg:flex">
                    <ChevronRight className="h-5 w-5 text-cyan-400/70" />
                  </div>
                )}
              </React.Fragment>
            );
          })}
        </div>

        {/* Stage Inspector */}
        <AnimatePresence mode="wait">
          <motion.div
            key={activeStage.id}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.25 }}
            className="mt-5 rounded-xl border border-cyan-400/20 bg-obsidian-950/80 p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-cyan-400" />
                <h3 className="font-display text-base font-semibold text-white">
                  {activeStage.title}
                </h3>
              </div>
              <span className="rounded-lg border border-slate-700 bg-obsidian-900 px-2.5 py-1 font-mono text-xs text-cyan-300">
                {activeStage.shape}
              </span>
            </div>
            <p className="mt-2 text-sm text-slate-300">{activeStage.desc}</p>
            <ul className="mt-3 grid gap-2 sm:grid-cols-3">
              {activeStage.details.map((d, i) => (
                <li
                  key={i}
                  className="rounded-lg border border-slate-800 bg-obsidian-900/70 px-3 py-2 text-xs text-slate-300"
                >
                  {d}
                </li>
              ))}
            </ul>
          </motion.div>
        </AnimatePresence>
      </div>

      {/* Dataset Split + Environment */}
      <div className="grid gap-5 md:grid-cols-3">
        {[
          { label: 'Training Split (HQ-MPSD)', val: `${metrics.meta.train_clips.toLocaleString()} clips`, sub: 'Balanced EN/DE/ES · 600 per class/lang' },
          { label: 'Validation Split (HQ-MPSD)', val: `${metrics.meta.val_clips.toLocaleString()} clips`, sub: 'Speaker-disjoint · threshold fitting only' },
          { label: 'Compute Environment', val: 'RTX 3050 Laptop GPU', sub: 'Python 3.14.3 · PyTorch 2.11.0+cu128' },
        ].map((card) => (
          <div key={card.label} className="glass-panel rounded-2xl p-5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              {card.label}
            </div>
            <div className="mt-1.5 font-display text-xl font-bold text-white">{card.val}</div>
            <div className="mt-1 text-xs text-slate-400">{card.sub}</div>
          </div>
        ))}
      </div>

      {/* Reproducibility SHA-256 Vault & Limitations */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="glass-panel rounded-2xl p-5 lg:col-span-7">
          <div className="mb-3 flex items-center gap-2">
            <ShieldCheck className="h-4.5 w-4.5 text-emerald-400" />
            <h2 className="font-display text-base font-semibold text-white">
              Reproducibility Hash Vault (SHA-256)
            </h2>
          </div>
          <div className="divide-y divide-slate-800/80">
            {hashRows.map((row) => (
              <div key={row.label} className="flex items-center justify-between gap-3 py-2.5">
                <div className="min-w-0">
                  <div className="text-xs font-medium text-slate-300">{row.label}</div>
                  <div className="truncate font-mono text-[11px] text-slate-500">{row.value}</div>
                </div>
                <button
                  onClick={() => copyText(row.label, row.value)}
                  className="shrink-0 rounded-lg border border-slate-700 bg-obsidian-900 p-1.5 text-slate-400 transition hover:border-cyan-400/50 hover:text-cyan-300"
                  title="Copy hash"
                >
                  {copiedHash === row.label ? (
                    <Check className="h-3.5 w-3.5 text-emerald-400" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" />
                  )}
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-5 lg:col-span-5">
          <div className="mb-3 flex items-center gap-2">
            <AlertCircle className="h-4.5 w-4.5 text-amber-400" />
            <h2 className="font-display text-base font-semibold text-white">
              Documented Limitations
            </h2>
          </div>
          <ul className="space-y-2.5 text-xs leading-relaxed text-slate-300">
            {LIMITATIONS.map((lim, i) => (
              <li
                key={i}
                className="flex items-start gap-2.5 rounded-xl border border-slate-800/80 bg-obsidian-900/60 p-3"
              >
                <span className="mt-0.5 font-mono text-[10px] font-semibold text-amber-400">
                  0{i + 1}
                </span>
                <span>{lim}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
