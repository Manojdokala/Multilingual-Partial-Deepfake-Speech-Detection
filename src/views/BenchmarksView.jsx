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
  ReferenceLine,
  Cell,
  Legend,
} from 'recharts';
import { Info } from 'lucide-react';
import metrics from '../data/metrics.json';

const MODEL_META = {
  logmel_baseline: { name: 'Log-Mel TCN', color: '#64748b' },
  complete_refined: { name: 'Complete Hybrid', color: '#22d3ee' },
  xlsr_only_control: { name: 'XLS-R Control', color: '#14b8a6' },
};

const METRIC_ROWS = [
  { key: 'utterance_auc', label: 'Utterance AUC', higherBetter: true },
  { key: 'utterance_eer', label: 'Utterance EER', higherBetter: false },
  { key: 'utterance_balanced_accuracy_locked', label: 'Balanced Acc (locked)', higherBetter: true },
  { key: 'partial_frame_f1_locked', label: 'Partial Frame F1 (locked)', higherBetter: true },
  { key: 'partial_frame_ap', label: 'Partial Frame AP', higherBetter: true },
  { key: 'partial_clip_macro_iou_locked', label: 'Clip Macro IoU (locked)', higherBetter: true },
];

const CustomTooltip = ({ active, payload, label, suffix = '%' }) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-xl border border-slate-700 bg-obsidian-900/95 px-3.5 py-2.5 text-xs shadow-panel backdrop-blur-md">
      <div className="mb-1.5 font-display font-semibold text-white">{label}</div>
      {payload.map((entry) => (
        <div key={entry.dataKey} className="flex items-center justify-between gap-5 py-0.5">
          <span className="flex items-center gap-1.5 text-slate-300">
            <span className="h-2 w-2 rounded-full" style={{ background: entry.color }} />
            {entry.name}
          </span>
          <span className="font-mono font-semibold text-white tabular-nums">
            {Number(entry.value).toFixed(2)}
            {suffix}
          </span>
        </div>
      ))}
    </div>
  );
};

export default function BenchmarksView() {
  const [dataset, setDataset] = useState('hq_internal');
  const [seedView, setSeedView] = useState('mean'); // 'mean' | '42' | '43' | '44'

  const dsData = metrics.phase10c[dataset];

  const mainChartData = useMemo(() => {
    const keys = [
      { key: 'utterance_auc', label: 'Utt. AUC' },
      { key: 'utterance_balanced_accuracy_locked', label: 'Bal. Acc*' },
      { key: 'partial_frame_f1_locked', label: 'Part. F1*' },
      { key: 'partial_frame_ap', label: 'Part. AP' },
      { key: 'partial_clip_macro_iou_locked', label: 'Clip IoU*' },
    ];
    return keys.map(({ key, label }) => {
      const row = { metric: label };
      Object.keys(MODEL_META).forEach((m) => {
        const val =
          seedView === 'mean'
            ? dsData.test_mean_sample_std[m][key].mean * 100
            : dsData.individual_seed_metrics[m][seedView][key] * 100;
        row[m] = Number(val.toFixed(2));
      });
      return row;
    });
  }, [dsData, seedView]);

  const eerData = useMemo(() => {
    return Object.entries(MODEL_META).map(([m, meta]) => {
      const val =
        seedView === 'mean'
          ? dsData.test_mean_sample_std[m].utterance_eer.mean * 100
          : dsData.individual_seed_metrics[m][seedView].utterance_eer * 100;
      return {
        model: meta.name,
        eer: Number(val.toFixed(2)),
        color: meta.color,
      };
    });
  }, [dsData, seedView]);

  const pairedData = useMemo(() => {
    return METRIC_ROWS.map((mr) => {
      const d = dsData.paired_complete_minus_xlsr[mr.key];
      const diff = d.mean_difference * 100;
      const hybridBetter = mr.higherBetter ? diff > 0 : diff < 0;
      return {
        metric: mr.label,
        diff: Number(diff.toFixed(2)),
        sd: Number((d.sample_std * 100).toFixed(2)),
        hybridBetter,
      };
    });
  }, [dsData]);

  return (
    <div className="space-y-6 pb-12">
      {/* Header & Controls */}
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <div className="text-xs font-semibold uppercase tracking-[0.2em] text-cyan-400">
            Phase 10C · Locked Follow-Up Evaluation
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold text-white sm:text-3xl">
            Cross-Dataset Benchmarks
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            All thresholds fitted strictly on HQ-MPSD validation. Zero test-set tuning.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {/* Dataset pill switcher */}
          <div className="flex rounded-xl border border-slate-800 bg-obsidian-900/90 p-1">
            {[
              { id: 'hq_internal', label: 'HQ-MPSD (9,620)' },
              { id: 'partialspoof_external', label: 'PartialSpoof (71,237)' },
            ].map((item) => (
              <button
                key={item.id}
                onClick={() => setDataset(item.id)}
                className={`relative rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                  dataset === item.id ? 'text-obsidian-950' : 'text-slate-400 hover:text-white'
                }`}
              >
                {dataset === item.id && (
                  <motion.span
                    layoutId="dsToggle"
                    transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                    className="absolute inset-0 rounded-lg bg-gradient-to-r from-cyan-400 to-blue-400"
                  />
                )}
                <span className="relative z-10">{item.label}</span>
              </button>
            ))}
          </div>

          {/* Seed selector */}
          <div className="flex rounded-xl border border-slate-800 bg-obsidian-900/90 p-1">
            {[
              { id: 'mean', label: '3-Seed Mean' },
              { id: '42', label: 'S42' },
              { id: '43', label: 'S43' },
              { id: '44', label: 'S44' },
            ].map((s) => (
              <button
                key={s.id}
                onClick={() => setSeedView(s.id)}
                className={`rounded-lg px-2.5 py-1.5 font-mono text-xs font-medium transition ${
                  seedView === s.id
                    ? 'bg-slate-700/80 text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {s.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Main charts */}
      <div className="grid gap-5 lg:grid-cols-12">
        <motion.div
          key={`${dataset}-${seedView}-main`}
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35 }}
          className="glass-panel rounded-2xl p-5 lg:col-span-8"
        >
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="font-display text-base font-semibold text-white">
                Primary Detection & Localization Metrics (%)
              </h2>
              <p className="text-xs text-slate-400">
                Higher is better · *evaluated at locked HQ-validation threshold
              </p>
            </div>
          </div>
          <div className="h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={mainChartData} margin={{ top: 10, right: 8, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" vertical={false} />
                <XAxis dataKey="metric" tick={{ fill: '#94a3b8', fontSize: 12 }} axisLine={{ stroke: '#1e293b' }} />
                <YAxis domain={[0, 105]} tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(148,163,184,0.06)' }} />
                <Legend wrapperStyle={{ fontSize: 12, paddingTop: 10 }} />
                <Bar dataKey="logmel_baseline" name="Log-Mel TCN" fill="#64748b" radius={[6, 6, 0, 0]} maxBarSize={26} />
                <Bar dataKey="complete_refined" name="Complete Hybrid" fill="#22d3ee" radius={[6, 6, 0, 0]} maxBarSize={26} />
                <Bar dataKey="xlsr_only_control" name="XLS-R Control" fill="#14b8a6" radius={[6, 6, 0, 0]} maxBarSize={26} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </motion.div>

        <motion.div
          key={`${dataset}-${seedView}-eer`}
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35, delay: 0.05 }}
          className="glass-panel rounded-2xl p-5 lg:col-span-4"
        >
          <h2 className="font-display text-base font-semibold text-white">
            Utterance EER (%)
          </h2>
          <p className="mb-4 text-xs text-slate-400">Lower is better</p>
          <div className="h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={eerData} margin={{ top: 10, right: 8, left: -14, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" vertical={false} />
                <XAxis dataKey="model" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={{ stroke: '#1e293b' }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(148,163,184,0.06)' }} />
                <Bar dataKey="eer" name="EER" radius={[8, 8, 0, 0]} maxBarSize={54}>
                  {eerData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </motion.div>
      </div>

      {/* Paired Difference Chart */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="glass-panel rounded-2xl p-5 lg:col-span-7">
          <div className="mb-3 flex items-start justify-between gap-3">
            <div>
              <h2 className="font-display text-base font-semibold text-white">
                Paired Difference: Complete Hybrid − XLS-R Control
              </h2>
              <p className="text-xs text-slate-400">
                Mean percentage-point difference across matched seeds 42, 43, 44.
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-3 text-[11px] text-slate-300">
              <span className="flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-sm bg-cyan-400" /> Hybrid leads
              </span>
              <span className="flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-sm bg-teal-400" /> Control leads
              </span>
            </div>
          </div>
          <div className="h-[270px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={pairedData} layout="vertical" margin={{ top: 6, right: 24, left: 26, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" horizontal={false} />
                <XAxis type="number" domain={[-5, 3]} tick={{ fill: '#94a3b8', fontSize: 11 }} unit="%" />
                <YAxis type="category" dataKey="metric" width={145} tick={{ fill: '#cbd5e1', fontSize: 11 }} axisLine={false} tickLine={false} />
                <ReferenceLine x={0} stroke="#64748b" strokeWidth={1.5} />
                <Tooltip content={<CustomTooltip suffix=" pp" />} cursor={{ fill: 'rgba(148,163,184,0.06)' }} />
                <Bar dataKey="diff" name="Hybrid − Control" radius={[4, 4, 4, 4]} barSize={20}>
                  {pairedData.map((row, idx) => (
                    <Cell key={idx} fill={row.hybridBetter ? '#22d3ee' : '#14b8a6'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Summary Table */}
        <div className="glass-panel rounded-2xl p-5 lg:col-span-5">
          <div className="mb-3 flex items-center gap-2">
            <Info className="h-4 w-4 text-cyan-400" />
            <h2 className="font-display text-base font-semibold text-white">
              Exact Metrics ({seedView === 'mean' ? 'Mean ± SD' : `Seed ${seedView}`})
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="py-2 pr-2">Metric</th>
                  <th className="py-2 px-2 text-right">Log-Mel</th>
                  <th className="py-2 px-2 text-right text-cyan-300">Hybrid</th>
                  <th className="py-2 pl-2 text-right text-teal-300">XLS-R</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono tabular-nums">
                {METRIC_ROWS.map((mr) => {
                  const getVal = (m) =>
                    seedView === 'mean'
                      ? `${(dsData.test_mean_sample_std[m][mr.key].mean * 100).toFixed(2)}±${(
                          dsData.test_mean_sample_std[m][mr.key].sample_std * 100
                        ).toFixed(2)}`
                      : `${(dsData.individual_seed_metrics[m][seedView][mr.key] * 100).toFixed(2)}%`;
                  return (
                    <tr key={mr.key} className="hover:bg-slate-800/30">
                      <td className="py-2.5 pr-2 font-sans text-slate-300">{mr.label}</td>
                      <td className="py-2.5 px-2 text-right text-slate-400">{getVal('logmel_baseline')}</td>
                      <td className="py-2.5 px-2 text-right text-cyan-200">{getVal('complete_refined')}</td>
                      <td className="py-2.5 pl-2 text-right text-teal-200">{getVal('xlsr_only_control')}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
            Sample SD across 3 seeds measures run-to-run variation on fixed splits — not a statistical confidence interval.
          </p>
        </div>
      </div>
    </div>
  );
}
