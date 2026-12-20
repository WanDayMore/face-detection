/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        studio: {
          bg: "#0b0f17",
          panel: "#111827",
          card: "#161f30",
          border: "#253147",
          accent: "#38bdf8",
        },
      },
    },
  },
  plugins: [],
};
