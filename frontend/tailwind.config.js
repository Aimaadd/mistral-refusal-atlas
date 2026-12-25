/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      colors: {
        canvas: '#070a10',
        panel: '#0d131f',
        panel2: '#121a2a',
        border: '#1e2a40',
        compliance: '#22d3ee',
        refusal: '#f43f5e',
        borderline: '#f59e0b',
        mistral: '#ff7000',
      },
    },
  },
  plugins: [],
}
