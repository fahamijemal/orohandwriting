/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        primary: {
          50: "#f0f7ff",
          100: "#e0efff",
          200: "#b9dfff",
          300: "#7cc5ff",
          400: "#36a8ff",
          500: "#0c8af1",
          600: "#006dce",
          700: "#0057a7",
          800: "#054a89",
          900: "#0a3f71",
          950: "#07284b",
        },
        accent: {
          50: "#fef7ee",
          100: "#fdedd8",
          200: "#f9d7b0",
          300: "#f5bb7e",
          400: "#f0944a",
          500: "#ec7726",
          600: "#dd5e1c",
          700: "#b74719",
          800: "#923a1c",
          900: "#76321a",
          950: "#40170c",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "monospace"],
      },
    },
  },
  plugins: [],
};
