/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: {
        display: ['"Space Grotesk"', 'system-ui', 'sans-serif'],
        sans: ['"Inter"', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
      colors: {
        obsidian: {
          950: '#04060b',
          900: '#080c14',
          850: '#0d1320',
          800: '#121a2b',
          700: '#1b263d',
        },
        signal: {
          cyan: '#22d3ee',
          teal: '#14b8a6',
          blue: '#3b82f6',
          indigo: '#6366f1',
          amber: '#f59e0b',
          rose: '#fb7185',
        },
      },
      boxShadow: {
        glow: '0 0 40px -12px rgba(34, 211, 238, 0.35)',
        panel: '0 12px 40px -18px rgba(0, 0, 0, 0.85)',
      },
    },
  },
  plugins: [],
};
