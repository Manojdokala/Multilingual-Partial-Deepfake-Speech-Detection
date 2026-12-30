import React, { useCallback, useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import Navbar from './components/Navbar.jsx';
import BackendModal from './components/BackendModal.jsx';
import OverviewView from './views/OverviewView.jsx';
import AnalyzerStudioView from './views/AnalyzerStudioView.jsx';
import BenchmarksView from './views/BenchmarksView.jsx';
import AblationsView from './views/AblationsView.jsx';
import ArchitectureView from './views/ArchitectureView.jsx';

const DEFAULT_API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8765';

export default function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [backendModalOpen, setBackendModalOpen] = useState(false);
  const [apiUrl, setApiUrl] = useState(() => {
    try {
      return localStorage.getItem('voxtrace_api_url') || DEFAULT_API;
    } catch {
      return DEFAULT_API;
    }
  });
  const [backendStatus, setBackendStatus] = useState({ connected: false });

  const checkBackend = useCallback(async (urlToCheck) => {
    const target = (urlToCheck || '').trim().replace(/\/+$/, '');
    if (!target) {
      setBackendStatus({ connected: false });
      return;
    }
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 2200);
      const res = await fetch(`${target}/api/status`, { signal: controller.signal });
      clearTimeout(timeout);
      if (res.ok) {
        const data = await res.json();
        setBackendStatus({ connected: true, ...data });
        return;
      }
    } catch {
      // Expected on Vercel without a local GPU server running
    }
    setBackendStatus({ connected: false });
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem('voxtrace_api_url', apiUrl);
    } catch {
      // ignore storage failures
    }
  }, [apiUrl]);

  // Only auto-probe localhost when running locally to avoid mixed-content noise on HTTPS Vercel
  useEffect(() => {
    const isHttps = window.location.protocol === 'https:';
    const isLocalTarget = apiUrl.startsWith('http://127.0.0.1') || apiUrl.startsWith('http://localhost');
    if (!isHttps || !isLocalTarget) {
      checkBackend(apiUrl);
    }
  }, [apiUrl, checkBackend]);

  const navigate = (tab) => {
    setActiveTab(tab);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="flex min-h-screen flex-col text-slate-100">
      <Navbar
        activeTab={activeTab}
        setActiveTab={navigate}
        backendStatus={backendStatus}
        onOpenBackend={() => setBackendModalOpen(true)}
      />

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 pt-6 sm:px-6 sm:pt-8">
        <AnimatePresence mode="wait">
          <motion.div
            key={activeTab}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
          >
            {activeTab === 'overview' && (
              <OverviewView onNavigate={navigate} backendConnected={backendStatus.connected} />
            )}
            {activeTab === 'analyzer' && (
              <AnalyzerStudioView
                apiUrl={apiUrl}
                backendStatus={backendStatus}
                onOpenBackend={() => setBackendModalOpen(true)}
              />
            )}
            {activeTab === 'benchmarks' && <BenchmarksView />}
            {activeTab === 'ablations' && <AblationsView />}
            {activeTab === 'architecture' && <ArchitectureView />}
          </motion.div>
        </AnimatePresence>
      </main>

      <footer className="border-t border-slate-800/70 bg-obsidian-950/60 py-5 text-center text-xs text-slate-500">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-2 px-4 sm:flex-row sm:px-6">
          <span>
            VoxTrace Research Console · Multilingual Deepfake Speech Detection (4-2 Project)
          </span>
          <span className="font-mono text-[11px] text-slate-600">
            Data sourced directly from Phase 8 & Phase 10C verified JSON reports
          </span>
        </div>
      </footer>

      <BackendModal
        open={backendModalOpen}
        onClose={() => setBackendModalOpen(false)}
        apiUrl={apiUrl}
        setApiUrl={setApiUrl}
        backendStatus={backendStatus}
        onCheck={checkBackend}
      />
    </div>
  );
}
