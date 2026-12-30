import React, { useEffect, useRef } from 'react';

export default function AmbientWaveformCanvas({ className = '', active = true }) {
  const canvasRef = useRef(null);
  const mouseRef = useRef({ x: 0.5, y: 0.5 });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let raf = 0;
    let phase = 0;

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    const onMove = (e) => {
      const rect = canvas.getBoundingClientRect();
      mouseRef.current = {
        x: (e.clientX - rect.left) / Math.max(1, rect.width),
        y: (e.clientY - rect.top) / Math.max(1, rect.height),
      };
    };
    window.addEventListener('pointermove', onMove, { passive: true });

    const layers = [
      { color: 'rgba(34, 211, 238, 0.55)', freq: 2.1, amp: 0.30, speed: 0.018, lw: 2.0 },
      { color: 'rgba(59, 130, 246, 0.42)', freq: 3.4, amp: 0.22, speed: 0.013, lw: 1.5 },
      { color: 'rgba(20, 184, 166, 0.35)', freq: 4.8, amp: 0.15, speed: -0.015, lw: 1.2 },
      { color: 'rgba(148, 163, 184, 0.16)', freq: 1.4, amp: 0.36, speed: 0.008, lw: 1.0 },
    ];

    const render = () => {
      const rect = canvas.getBoundingClientRect();
      const w = rect.width;
      const h = rect.height;
      ctx.clearRect(0, 0, w, h);

      // Subtle center baseline
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.09)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      ctx.stroke();

      const mx = mouseRef.current.x;
      const my = mouseRef.current.y;

      layers.forEach((layer, idx) => {
        ctx.beginPath();
        ctx.strokeStyle = layer.color;
        ctx.lineWidth = layer.lw;
        const steps = 140;
        for (let i = 0; i <= steps; i++) {
          const t = i / steps;
          const x = t * w;
          // Smooth window taper at edges
          const envelope = Math.sin(t * Math.PI);
          // Localized pulse near cursor
          const dist = Math.abs(t - mx);
          const cursorBoost = 1 + 0.55 * Math.exp(-dist * dist * 14) * (1 - Math.abs(my - 0.5));
          const wave =
            Math.sin(t * Math.PI * 2 * layer.freq + phase * layer.speed * 60 + idx * 1.1) * 0.65 +
            Math.sin(t * Math.PI * 2 * (layer.freq * 1.9) - phase * layer.speed * 42) * 0.35;
          const y = h / 2 + wave * h * layer.amp * envelope * cursorBoost;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      });

      // Vertical bar spectrogram shimmer underneath
      const bars = 56;
      for (let i = 0; i < bars; i++) {
        const t = i / (bars - 1);
        const x = t * w;
        const env = Math.sin(t * Math.PI);
        const val =
          (Math.abs(Math.sin(t * 14 + phase * 0.032)) * 0.55 +
            Math.abs(Math.cos(t * 27 - phase * 0.021)) * 0.45) *
          env;
        const bh = val * h * 0.32;
        ctx.fillStyle = `rgba(34, 211, 238, ${0.06 + val * 0.14})`;
        ctx.fillRect(x - 1.5, h / 2 - bh / 2, 3, bh);
      }

      if (active) {
        phase += 1;
        raf = requestAnimationFrame(render);
      }
    };

    render();
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      window.removeEventListener('pointermove', onMove);
    };
  }, [active]);

  return <canvas ref={canvasRef} className={`block w-full h-full ${className}`} />;
}
