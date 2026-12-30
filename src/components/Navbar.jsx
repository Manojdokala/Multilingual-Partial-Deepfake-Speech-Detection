import React from 'react';
import { motion } from 'framer-motion';
import {
  LayoutDashboard,
  AudioLines,
  BarChart3,
  Layers,
  Cpu,
  Server,
} from 'lucide-react';

const NAV_ITEMS = [
  { id: 'overview', label: 'Detect', icon: LayoutDashboard },
  { id: 'analyzer', label: 'Analyzer Studio', icon: AudioLines },
  { id: 'benchmarks', label: 'Benchmarks', icon: BarChart3 },
  { id: 'ablations', label: 'Ablations', icon: Layers },
  { id: 'architecture', label: 'Architecture', icon: Cpu },
];

export default function Navbar({ activeTab, setActiveTab, backendStatus, onOpenBackend }) {
  const connected = backendStatus?.connected;

  return (
    <header className="sticky top-0 z-40 border-b border-slate-800/70 bg-obsidian-950/75 backdrop-blur-xl">
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-3 sm:px-6">
        {/* Brand */}
        <button
          onClick={() => setActiveTab('overview')}
          className="group flex items-center gap-3 text-left focus:outline-none"
        >
          <div className="relative flex h-9 w-9 items-center justify-center rounded-xl border border-cyan-400/35 bg-gradient-to-br from-cyan-500/20 via-blue-500/15 to-teal-500/20 shadow-glow">
            <svg viewBox="0 0 24 24" className="h-5 w-5 text-cyan-300 transition-transform group-hover:scale-110" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
              <path d="M2 12h3l2.2-7 3.2 14 3.2-10 2.5 6 2.1-3H22" />
            </svg>
          </div>
          <div className="hidden sm:block">
            <div className="font-display text-sm font-bold tracking-wide text-slate-100">
              VOX<span className="text-cyan-400">TRACE</span>
            </div>
            <div className="text-[10px] font-medium uppercase tracking-[0.18em] text-slate-400">
              Speech Forensics Lab
            </div>
          </div>
        </button>

        {/* Center Tabs */}
        <nav className="flex items-center gap-1 overflow-x-auto rounded-full border border-slate-800/90 bg-obsidian-900/80 p-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`relative flex items-center gap-1.5 whitespace-nowrap rounded-full px-3.5 py-1.5 text-xs font-medium transition-colors sm:text-[13px] ${
                  isActive ? 'text-white' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {isActive && (
                  <motion.span
                    layoutId="activeNavPill"
                    transition={{ type: 'spring', stiffness: 420, damping: 34 }}
                    className="absolute inset-0 rounded-full border border-cyan-400/35 bg-gradient-to-r from-cyan-500/20 via-blue-500/20 to-teal-500/15 shadow-sm"
                  />
                )}
                <Icon className="relative z-10 h-3.5 w-3.5" />
                <span className="relative z-10">{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Status / Connect Backend */}
        <button
          onClick={onOpenBackend}
          className={`flex shrink-0 items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium transition-all ${
            connected
              ? 'border-emerald-400/40 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20'
              : 'border-slate-700/80 bg-obsidian-850/80 text-slate-300 hover:border-cyan-400/40 hover:text-cyan-200'
          }`}
        >
          <span className="relative flex h-2 w-2">
            {connected && (
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
            )}
            <span
              className={`relative inline-flex h-2 w-2 rounded-full ${
                connected ? 'bg-emerald-400' : 'bg-cyan-400'
              }`}
            />
          </span>
          <Server className="hidden h-3.5 w-3.5 sm:inline" />
          <span className="hidden md:inline">
            {connected ? 'GPU Live' : 'Showcase Mode'}
          </span>
        </button>
      </div>
    </header>
  );
}
