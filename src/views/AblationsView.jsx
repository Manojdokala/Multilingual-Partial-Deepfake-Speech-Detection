import React, { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
  Legend,
} from 'recharts';
import metrics from '../data/metrics.json';

const PRETTY_MODEL = {
  baseline: 'Log-Mel Baseline',
  complete_refined: 'Complete Refined',
  no_localization_loss: 'No Loc. Loss',
  no_grl: 'No GRL',
  fixed_fusion: 'Fixed Fusion',
  uniform_temporal: 'Uniform Temporal',
  no_acoustic_descriptors: 'No Acoustic Desc.',
};

const ABL_METRICS = [
  { id: 'utterance_eer', label: 'Utterance EER (↓)', lowerBetter: true },
  { id: 'partial_ap', label: 'Partial Frame AP (↑)', lowerBetter: false },
  { id: 'partial_f1_locked', label: 'Partial Frame F1* (↑)', lowerBetter: false },
  { id: 'utterance_auc', label: 'Utterance AUC (↑)', lowerBetter: false },
];

export default function AblationsView() {
  const [dataset, setDataset] = useState('partialspoof_external');
  const [metricKey, setMetricKey] = useState('partial_ap');

  const activeMetric = ABL_METRICS.find((m) => m.id === metricKey);
  const models = metrics.phase8_ablation.datasets[dataset].models;
  const completeVal = models.complete_refined[metricKey] * 100;

  const ablationData = useMemo(() => {
    return metrics.phase8_ablation.model_order.map((key) => {
      const val = models[key][metricKey] * 100;
      return {
        key,
        name: PRETTY_MODEL[key],
        value: Number(val.toFixed(2)),
        delta: Number((val - completeVal).toFixed(2)),
      };
    });
  }, [models, metricKey, completeVal]);

  const langData = useMemo(() => {
    return ['English', 'German', 'Spanish'].map((lang) => ({
      language: lang,
      baseAuc: Number((metrics.per_language_hq[lang].logmel_baseline.auc_mean * 100).toFixed(2)),
      hybAuc: Number((metrics.per_language_hq[lang].complete_refined.auc_mean * 100).toFixed(2)),
      xlsrAuc: Number((metrics.per_language_hq[lang].xlsr_only_control.auc_mean * 100).toFixed(2)),
      baseAp:
        lang !== 'English'
          ? Number((metrics.per_language_hq[lang].logmel_baseline.partial_ap_mean * 100).toFixed(2))
          : null,
      hybAp:
        lang !== 'English'
          ? Number((metrics.per_language_hq[lang].complete_refined.partial_ap_mean * 100).toFixed(2))
          : null,
      xlsrAp:
        lang !== 'English'
          ? Number((metrics.per_language_hq[lang].xlsr_only_control.partial_ap_mean * 100).toFixed(2))
          : null,
    }));
  }, []);

  const cmData = (dsKey) => {
    const md = metrics.phase8_ablation.datasets[dsKey].models.complete_refined;
    const c = md.utterance_locked;
    const totalNeg = c.tn + c.fp;
    const totalPos = c.tp + c.fn;
    return {
      title: dsKey === 'hq_internal' ? 'HQ-MPSD Internal (9,620)' : 'PartialSpoof External (71,237)',
      thr: md.thresholds.utterance_eer,
      balAcc: c.balanced_accuracy * 100,
      fpr: c.false_positive_rate * 100,
      fnr: c.false_negative_rate * 100,
      cells: [
        { label: 'TN', sub: 'True Bona fide', count: c.tn, pct: (c.tn / totalNeg) * 100, good: true },
        { label: 'FP', sub: 'False Alarm', count: c.fp, pct: (c.fp / totalNeg) * 100, good: false },
        { label: 'FN', sub: 'Missed Spoof', count: c.fn, pct: (c.fn / totalPos) * 100, good: false },
        { label: 'TP', sub: 'Caught Spoof', count: c.tp, pct: (c.tp / totalPos) * 100, good: true },
      ],
    };
  };

  return (
    <div className="space-y-6 pb-12">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <div className="text-xs font-semibold uppercase tracking-[0.2em] text-teal-400">
            Phase 8 · Component Ablations & Error Analysis
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold text-white sm:text-3xl">
            Ablations & Per-Language Lab
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Isolating localization loss, GRL, adaptive fusion, temporal gate, and acoustic descriptors (seed 42).
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <div className="flex rounded-xl border border-slate-800 bg-obsidian-900/90 p-1">
            {[
              { id: 'hq_internal', label: 'HQ-MPSD' },
              { id: 'partialspoof_external', label: 'PartialSpoof' },
            ].map((item) => (
              <button
                key={item.id}
                onClick={() => setDataset(item.id)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  dataset === item.id
                    ? 'bg-gradient-to-r from-cyan-400 to-teal-400 text-obsidian-950'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>
          <select
            value={metricKey}
            onChange={(e) => setMetricKey(e.target.value)}
            className="rounded-xl border border-slate-800 bg-obsidian-900 px-3 py-1.5 text-xs font-medium text-slate-200 focus:border-cyan-400 focus:outline-none"
          >
            {ABL_METRICS.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Ablation horizontal bars */}
      <motion.div
        key={`${dataset}-${metricKey}`}
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.35 }}
        className="glass-panel rounded-2xl p-5"
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-display text-base font-semibold text-white">
            7-Model Ablation Comparison — {activeMetric.label}
          </h2>
          <span className="font-mono text-xs text-slate-400">
            Complete Refined reference: <span className="text-cyan-300">{completeVal.toFixed(2)}%</span>
          </span>
        </div>

        <div className="h-[310px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={ablationData} layout="vertical" margin={{ top: 6, right: 32, left: 20, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" horizontal={false} />
              <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} unit="%" />
              <YAxis type="category" dataKey="name" width={130} tick={{ fill: '#e2e8f0', fontSize: 12 }} axisLine={false} tickLine={false} />
              <Tooltip
                cursor={{ fill: 'rgba(148,163,184,0.06)' }}
                content={({ active, payload }) => {
                  if (!active || !payload?.length) return null;
                  const row = payload[0].payload;
                  return (
                    <div className="rounded-xl border border-slate-700 bg-obsidian-900/95 px-3.5 py-2.5 text-xs shadow-panel">
                      <div className="font-semibold text-white">{row.name}</div>
                      <div className="mt-1 font-mono text-cyan-300">
                        {row.value.toFixed(2)}%{' '}
                        <span className="text-slate-400">
                          ({row.delta >= 0 ? '+' : ''}
                          {row.delta.toFixed(2)} pp vs. Complete)
                        </span>
                      </div>
                    </div>
                  );
                }}
              />
              <Bar dataKey="value" radius={[0, 8, 8, 0]} barSize={24}>
                {ablationData.map((row) => (
                  <Cell
                    key={row.key}
                    fill={
                      row.key === 'complete_refined'
                        ? '#22d3ee'
                        : row.key === 'baseline'
                        ? '#475569'
                        : '#3b82f6'
                    }
                    fillOpacity={row.key === 'complete_refined' ? 1 : 0.78}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </motion.div>

      {/* Per-Language Breakdown */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="glass-panel rounded-2xl p-5">
          <h2 className="font-display text-base font-semibold text-white">
            HQ-MPSD Per-Language Utterance AUC (%)
          </h2>
          <p className="mb-3 text-xs text-slate-400">3-seed mean across English, German & Spanish</p>
          <div className="h-[245px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={langData} margin={{ top: 8, right: 8, left: -12, bottom: 2 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" vertical={false} />
                <XAxis dataKey="language" tick={{ fill: '#cbd5e1', fontSize: 12 }} />
                <YAxis domain={[88, 101]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip contentStyle={{ background: '#080c14', border: '1px solid #334155', borderRadius: 12, fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="baseAuc" name="Log-Mel" fill="#64748b" radius={[5, 5, 0, 0]} maxBarSize={26} />
                <Bar dataKey="hybAuc" name="Complete Hybrid" fill="#22d3ee" radius={[5, 5, 0, 0]} maxBarSize={26} />
                <Bar dataKey="xlsrAuc" name="XLS-R Control" fill="#14b8a6" radius={[5, 5, 0, 0]} maxBarSize={26} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-5">
          <h2 className="font-display text-base font-semibold text-white">
            Partial Frame AP by Language (DE & ES)
          </h2>
          <p className="mb-3 text-xs text-slate-400">
            English HQ-MPSD subset has no frame-level partial annotations.
          </p>
          <div className="h-[245px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={langData.filter((l) => l.hybAp !== null)} margin={{ top: 8, right: 8, left: -12, bottom: 2 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" vertical={false} />
                <XAxis dataKey="language" tick={{ fill: '#cbd5e1', fontSize: 12 }} />
                <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip contentStyle={{ background: '#080c14', border: '1px solid #334155', borderRadius: 12, fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="baseAp" name="Log-Mel" fill="#64748b" radius={[5, 5, 0, 0]} maxBarSize={32} />
                <Bar dataKey="hybAp" name="Complete Hybrid" fill="#22d3ee" radius={[5, 5, 0, 0]} maxBarSize={32} />
                <Bar dataKey="xlsrAp" name="XLS-R Control" fill="#14b8a6" radius={[5, 5, 0, 0]} maxBarSize={32} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Confusion Matrices */}
      <div className="grid gap-5 md:grid-cols-2">
        {['hq_internal', 'partialspoof_external'].map((dsKey) => {
          const cm = cmData(dsKey);
          return (
            <div key={dsKey} className="glass-panel rounded-2xl p-5">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="font-display text-base font-semibold text-white">{cm.title}</h3>
                  <p className="font-mono text-[11px] text-slate-400">
                    Locked thr {cm.thr.toFixed(4)} · BalAcc {cm.balAcc.toFixed(2)}%
                  </p>
                </div>
                <div className="flex gap-2 font-mono text-[11px]">
                  <span className="rounded-md bg-slate-800 px-2 py-1 text-slate-300">
                    FPR {cm.fpr.toFixed(2)}%
                  </span>
                  <span className="rounded-md bg-slate-800 px-2 py-1 text-slate-300">
                    FNR {cm.fnr.toFixed(2)}%
                  </span>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                {cm.cells.map((cell) => (
                  <motion.div
                    key={cell.label}
                    whileHover={{ scale: 1.02 }}
                    className={`rounded-xl border p-4 text-center transition ${
                      cell.good
                        ? 'border-cyan-400/25 bg-gradient-to-br from-cyan-500/18 to-blue-500/10'
                        : 'border-rose-400/20 bg-rose-500/8'
                    }`}
                  >
                    <div className="text-[10px] font-semibold uppercase tracking-widest text-slate-400">
                      {cell.label} · {cell.sub}
                    </div>
                    <div className="mt-1 font-display text-2xl font-bold text-white tabular-nums">
                      {cell.pct.toFixed(2)}%
                    </div>
                    <div className="font-mono text-xs text-slate-300 tabular-nums">
                      {cell.count.toLocaleString('en-US')} clips
                    </div>
                  </motion.div>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
