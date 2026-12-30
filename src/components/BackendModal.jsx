import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { X, Server, CheckCircle2, AlertCircle, RefreshCw, Terminal } from 'lucide-react';

export default function BackendModal({ open, onClose, apiUrl, setApiUrl, backendStatus, onCheck }) {
  const [input, setInput] = useState(apiUrl);
  const [checking, setChecking] = useState(false);

  const handleSave = async () => {
    const cleaned = input.trim().replace(/\/+$/, '');
    setApiUrl(cleaned);
    setChecking(true);
    await onCheck(cleaned);
    setChecking(false);
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
          onClick={onClose}
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.94, y: 12 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.95, y: 10 }}
            transition={{ type: 'spring', stiffness: 360, damping: 30 }}
            className="glass-panel w-full max-w-lg rounded-2xl p-6 shadow-panel"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-4">
              <div className="flex items-center gap-3">
                <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-400/30 bg-cyan-500/10 text-cyan-300">
                  <Server className="h-5 w-5" />
                </div>
                <div>
                  <h3 className="font-display text-lg font-semibold text-white">
                    Inference Backend Connector
                  </h3>
                  <p className="text-xs text-slate-400">
                    Connect a live GPU PyTorch server or stay in standalone Vercel mode.
                  </p>
                </div>
              </div>
              <button
                onClick={onClose}
                className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-5 space-y-4">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Backend API Base URL
                </label>
                <div className="flex gap-2">
                  <input
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    placeholder="http://127.0.0.1:8765"
                    className="w-full rounded-xl border border-slate-700 bg-obsidian-900 px-3.5 py-2.5 font-mono text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
                  />
                  <button
                    onClick={handleSave}
                    disabled={checking}
                    className="flex shrink-0 items-center gap-1.5 rounded-xl bg-cyan-500 px-4 py-2.5 text-xs font-semibold text-obsidian-950 transition hover:bg-cyan-400 disabled:opacity-60"
                  >
                    <RefreshCw className={`h-3.5 w-3.5 ${checking ? 'animate-spin' : ''}`} />
                    Test
                  </button>
                </div>
              </div>

              <div
                className={`flex items-start gap-2.5 rounded-xl border p-3 text-xs ${
                  backendStatus?.connected
                    ? 'border-emerald-400/30 bg-emerald-500/10 text-emerald-200'
                    : 'border-slate-700/80 bg-obsidian-900/70 text-slate-300'
                }`}
              >
                {backendStatus?.connected ? (
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                ) : (
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />
                )}
                <div>
                  {backendStatus?.connected ? (
                    <>
                      <div className="font-semibold text-emerald-300">
                        Live GPU Backend Connected
                      </div>
                      <div className="mt-0.5 text-emerald-200/80">
                        GPU: {backendStatus.gpu || 'CUDA'} · Model: {backendStatus.model}
                      </div>
                    </>
                  ) : (
                    <>
                      <div className="font-semibold text-slate-200">
                        Standalone Showcase Mode Active
                      </div>
                      <div className="mt-0.5 text-slate-400">
                        All 4 dataset examples use real pre-computed Phase 8 model scores, and uploaded audio runs real browser-side acoustic & spectral visualization. Zero predictions are fabricated.
                      </div>
                    </>
                  )}
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-obsidian-900/80 p-3.5 text-xs text-slate-400">
                <div className="mb-1.5 flex items-center gap-1.5 font-medium text-slate-200">
                  <Terminal className="h-3.5 w-3.5 text-cyan-400" />
                  Why Vercel can’t run XLS-R-300M directly
                </div>
                <p className="leading-relaxed">
                  Vercel serverless functions have no CUDA GPU and cannot bundle a 1.21 GB PyTorch encoder. For live neural inference from a public Vercel URL, run <code className="rounded bg-slate-800 px-1 text-cyan-300">Run_Analyzer.cmd</code> locally and expose port 8765 via Cloudflare Tunnel or ngrok, then paste the HTTPS URL above (with CORS enabled).
                </p>
              </div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
