module.exports = {
  content: {
    relative: true,
    files: ["../static/index.html", "../static/app.js"]
  },
  darkMode: "class",
  safelist: [
    "bg-sky-500/15", "text-sky-300", "border-sky-500/35", "hover:bg-sky-500/25",
    "bg-amber-500/15", "text-amber-300", "border-amber-500/35", "hover:bg-amber-500/25",
    "bg-rose-500/15", "text-rose-300", "border-rose-500/35", "hover:bg-rose-500/25",
    "bg-purple-500/15", "text-purple-300", "border-purple-500/35", "hover:bg-purple-500/25",
    "bg-orange-500/15", "text-orange-300", "border-orange-500/35", "hover:bg-orange-500/25",
    "bg-yellow-500/15", "text-yellow-300", "border-yellow-500/35", "hover:bg-yellow-500/25",
    "bg-red-500/15", "text-red-300", "border-red-500/35", "hover:bg-red-500/25",
    "bg-teal-500/15", "text-teal-300", "border-teal-500/35", "hover:bg-teal-500/25",
    "bg-indigo-500/15", "text-indigo-300", "border-indigo-500/35", "hover:bg-indigo-500/25",
    "bg-pink-500/15", "text-pink-300", "border-pink-500/35", "hover:bg-pink-500/25",
    "bg-fuchsia-500/15", "text-fuchsia-300", "border-fuchsia-500/35", "hover:bg-fuchsia-500/25",
    "bg-cyan-500/15", "text-cyan-300", "border-cyan-500/35", "hover:bg-cyan-500/25",
    "bg-emerald-500/15", "text-emerald-300", "border-emerald-500/35", "hover:bg-emerald-500/25",
    "bg-blue-500/15", "text-blue-300", "border-blue-500/35", "hover:bg-blue-500/25",
    "bg-violet-500/15", "text-violet-300", "border-violet-500/35", "hover:bg-violet-500/25",
    "bg-lime-500/15", "text-lime-300", "border-lime-500/35", "hover:bg-lime-500/25",
    "bg-slate-600/25", "text-slate-200", "border-slate-500/40", "hover:bg-slate-600/35",
    "bg-zinc-700/30", "text-zinc-300", "border-zinc-500/40", "hover:bg-zinc-700/45",
    "bg-amber-600/20", "text-amber-200", "border-amber-500/35", "hover:bg-amber-600/30",
    "bg-indigo-400/15", "text-indigo-200", "border-indigo-400/35", "hover:bg-indigo-400/25",
    "bg-orange-600/20", "text-orange-200", "hover:bg-orange-600/30",
    "bg-emerald-400", "bg-amber-400", "bg-rose-400",
    "border-emerald-500/30", "border-amber-500/30", "border-rose-500/30",
    "hidden", "flex"
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "sans-serif"],
        display: ["Plus Jakarta Sans", "sans-serif"],
        mono: ["JetBrains Mono", "monospace"]
      },
      colors: {
        obsidian: "#0b0d14",
        card: "#131622",
        cardHover: "#191d2d",
        borderSubtle: "#22273a"
      }
    }
  },
  plugins: []
};
