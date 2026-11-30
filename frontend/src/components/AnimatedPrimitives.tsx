import React, { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import { CheckCircle2, Cpu, Database, GitBranch, Layers, Sparkles, Zap } from "lucide-react";

/**
 * 60fps Neural Constellation Canvas Background
 */
export const NeuralBackground: React.FC = () => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let animId = 0;
    const resize = () => {
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
    };
    resize();
    window.addEventListener("resize", resize);

    const count = 48;
    const nodes = Array.from({ length: count }, () => ({
      x: Math.random() * canvas.width,
      y: Math.random() * canvas.height,
      vx: (Math.random() - 0.5) * 0.45,
      vy: (Math.random() - 0.5) * 0.45,
      r: Math.random() * 1.8 + 1,
    }));

    const draw = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      for (let i = 0; i < count; i++) {
        const a = nodes[i];
        a.x += a.vx;
        a.y += a.vy;
        if (a.x < 0 || a.x > canvas.width) a.vx *= -1;
        if (a.y < 0 || a.y > canvas.height) a.vy *= -1;

        ctx.beginPath();
        ctx.arc(a.x, a.y, a.r, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(34, 211, 238, 0.45)";
        ctx.fill();

        for (let j = i + 1; j < count; j++) {
          const b = nodes[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const dist = Math.hypot(dx, dy);
          if (dist < 145) {
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.strokeStyle = `rgba(99, 102, 241, ${(1 - dist / 145) * 0.22})`;
            ctx.lineWidth = 1;
            ctx.stroke();
          }
        }
      }
      animId = requestAnimationFrame(draw);
    };
    draw();

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", resize);
    };
  }, []);

  return <canvas ref={canvasRef} className="pointer-events-none fixed inset-0 z-0 opacity-75" />;
};

/**
 * Smooth Count-Up KPI Number
 */
export const AnimatedCounter: React.FC<{
  value: number;
  prefix?: string;
  suffix?: string;
  decimals?: number;
}> = ({ value, prefix = "", suffix = "", decimals = 0 }) => {
  const [display, setDisplay] = useState(0);

  useEffect(() => {
    const start = performance.now();
    const duration = 850;
    let raf = 0;
    const tick = (now: number) => {
      const p = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      setDisplay(value * eased);
      if (p < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [value]);

  const formatted = display.toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  return (
    <span>
      {prefix}
      {formatted}
      {suffix}
    </span>
  );
};

/**
 * Animated SVG Circular Ring Gauge
 */
export const QualityRing: React.FC<{
  score: number;
  label: string;
  size?: number;
  color?: string;
}> = ({ score, label, size = 124, color = "#22d3ee" }) => {
  const stroke = 9;
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(100, score));
  const offset = c - (clamped / 100) * c;

  return (
    <div className="relative flex flex-col items-center justify-center">
      <svg width={size} height={size} className="-rotate-90">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="transparent"
          stroke="rgba(148, 163, 184, 0.14)"
          strokeWidth={stroke}
        />
        <motion.circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="transparent"
          stroke={color}
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={c}
          initial={{ strokeDashoffset: c }}
          animate={{ strokeDashoffset: offset }}
          transition={{ duration: 1.1, ease: "easeOut" }}
          style={{ filter: `drop-shadow(0 0 8px ${color})` }}
        />
      </svg>
      <div className="absolute flex flex-col items-center">
        <span className="text-xl font-bold text-white">
          <AnimatedCounter value={clamped} decimals={1} suffix="%" />
        </span>
        <span className="text-[10px] uppercase tracking-wider text-slate-400">{label}</span>
      </div>
    </div>
  );
};

/**
 * Animated PyTorch Neural Network Topology SVG
 */
export const NeuralNetVisualizer: React.FC<{
  architecture?: Array<{ layer: string; units: number; activation: string }>;
  isTraining?: boolean;
}> = ({ architecture, isTraining = false }) => {
  const layers = architecture?.length
    ? architecture.map((l, idx) => ({
        name: l.layer,
        nodes: Math.min(6, Math.max(2, idx === 0 ? 5 : idx === architecture.length - 1 ? 2 : 4)),
        units: l.units,
        act: l.activation,
      }))
    : [
        { name: "Input", nodes: 5, units: 14, act: "Linear" },
        { name: "Hidden 1", nodes: 4, units: 64, act: "GELU" },
        { name: "Hidden 2", nodes: 3, units: 32, act: "GELU" },
        { name: "Output", nodes: 2, units: 1, act: "Sigmoid" },
      ];

  const width = 560;
  const height = 220;
  const xStep = width / (layers.length + 1);

  const coords = layers.map((layer, li) => {
    const x = xStep * (li + 1);
    const yStep = height / (layer.nodes + 1);
    return Array.from({ length: layer.nodes }, (_, ni) => ({
      x,
      y: yStep * (ni + 1),
    }));
  });

  return (
    <div className="relative overflow-hidden rounded-xl border border-cyan-500/20 bg-slate-950/70 p-4">
      <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
        <span className="flex items-center gap-1.5 font-medium text-cyan-300">
          <Cpu className="h-3.5 w-3.5" /> Live Neural Topology
        </span>
        <span className={isTraining ? "animate-pulse text-emerald-400" : "text-slate-400"}>
          {isTraining ? "Forward + Backprop Active..." : "LayerNorm + GELU + AdamW"}
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-48 w-full">
        {coords.slice(0, -1).map((layerNodes, li) =>
          layerNodes.map((src, si) =>
            coords[li + 1].map((dst, di) => (
              <motion.line
                key={`e-${li}-${si}-${di}`}
                x1={src.x}
                y1={src.y}
                x2={dst.x}
                y2={dst.y}
                stroke="rgba(56, 189, 248, 0.35)"
                strokeWidth={1.3}
                initial={{ opacity: 0.2 }}
                animate={{
                  opacity: isTraining ? [0.2, 0.9, 0.2] : [0.2, 0.55, 0.2],
                }}
                transition={{
                  duration: isTraining ? 0.9 : 2.8,
                  repeat: Infinity,
                  delay: (li * 0.2 + si * 0.08) % 1.2,
                }}
              />
            ))
          )
        )}
        {coords.map((layerNodes, li) =>
          layerNodes.map((pt, ni) => (
            <motion.g key={`n-${li}-${ni}`}>
              <motion.circle
                cx={pt.x}
                cy={pt.y}
                r={9}
                fill={li === 0 ? "#0ea5e9" : li === coords.length - 1 ? "#10b981" : "#7c3aed"}
                fillOpacity={0.25}
                stroke={li === 0 ? "#38bdf8" : li === coords.length - 1 ? "#34d399" : "#a78bfa"}
                strokeWidth={2}
                animate={{ scale: isTraining ? [1, 1.22, 1] : [1, 1.08, 1] }}
                transition={{ duration: isTraining ? 0.7 : 2.2, repeat: Infinity, delay: li * 0.2 }}
              />
            </motion.g>
          ))
        )}
      </svg>
      <div className="mt-1 grid grid-cols-4 gap-2 text-center text-[11px]">
        {layers.map((l) => (
          <div key={l.name} className="rounded-lg bg-slate-900/80 px-2 py-1">
            <div className="font-semibold text-slate-200">{l.name}</div>
            <div className="text-cyan-400">{l.units} units · {l.act}</div>
          </div>
        ))}
      </div>
    </div>
  );
};

/**
 * Animated Enterprise Architecture Flow Diagram
 */
export const ArchitecturePulse: React.FC = () => {
  const tiers = [
    { icon: Sparkles, title: "Animated Web UI", sub: "10 Enterprise Modules", color: "from-cyan-500 to-blue-500" },
    { icon: Zap, title: "FastAPI REST Core", sub: "Async Pydantic API", color: "from-blue-500 to-indigo-500" },
    { icon: Cpu, title: "Data · ML · PyTorch", sub: "Pandas, Sklearn, DL", color: "from-violet-500 to-purple-500" },
    { icon: Database, title: "RAG Vector Engine", sub: "FAISS + Document AI", color: "from-fuchsia-500 to-pink-500" },
    { icon: GitBranch, title: "LangGraph Agents", sub: "Multi-Node Reasoning", color: "from-emerald-500 to-teal-500" },
    { icon: Layers, title: "Evaluation Guard", sub: "Metrics & Grounding", color: "from-amber-500 to-orange-500" },
  ];

  return (
    <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
      {tiers.map((t, idx) => {
        const Icon = t.icon;
        return (
          <motion.div
            key={t.title}
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: idx * 0.08 }}
            className="glass-card glass-card-hover relative overflow-hidden rounded-xl p-3"
          >
            <motion.div
              className="absolute inset-x-0 top-0 h-0.5 bg-gradient-to-r from-transparent via-cyan-400 to-transparent"
              animate={{ x: ["-100%", "100%"] }}
              transition={{ duration: 2.6, repeat: Infinity, delay: idx * 0.35 }}
            />
            <div className={`mb-2 inline-flex rounded-lg bg-gradient-to-br ${t.color} p-2 text-white shadow-lg`}>
              <Icon className="h-4 w-4" />
            </div>
            <div className="text-xs font-semibold text-white">{t.title}</div>
            <div className="text-[11px] text-slate-400">{t.sub}</div>
          </motion.div>
        );
      })}
    </div>
  );
};

/**
 * Animated LangGraph Execution Trace Nodes
 */
export const LangGraphFlow: React.FC<{
  trace: Array<{ node: string; status: string; duration_ms: number; summary: string }>;
  running?: boolean;
}> = ({ trace, running = false }) => {
  const defaultNodes = [
    "Intent Router",
    "AI Data Analyst",
    "ML/DL Strategist",
    "RAG Document Retriever",
    "Decision Synthesizer",
    "Quality & Grounding Guard",
  ];
  const items = trace.length
    ? trace
    : defaultNodes.map((n) => ({
        node: n,
        status: running ? "active" : "ready",
        duration_ms: 0,
        summary: "Awaiting LangGraph workflow trigger",
      }));

  return (
    <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
      {items.map((step, idx) => {
        const isDone = step.status === "completed";
        return (
          <motion.div
            key={step.node}
            initial={{ opacity: 0, scale: 0.94 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ delay: idx * 0.09 }}
            className={`relative rounded-xl border p-3.5 transition-all ${
              isDone
                ? "border-emerald-500/40 bg-emerald-950/20 shadow-[0_0_20px_rgba(16,185,129,0.12)]"
                : "border-cyan-500/20 bg-slate-900/60"
            }`}
          >
            <div className="mb-1.5 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="flex h-6 w-6 items-center justify-center rounded-full bg-cyan-500/20 text-xs font-bold text-cyan-300">
                  {idx + 1}
                </span>
                <span className="text-sm font-semibold text-white">{step.node}</span>
              </div>
              {isDone ? (
                <span className="flex items-center gap-1 rounded-full bg-emerald-500/20 px-2 py-0.5 text-[11px] text-emerald-300">
                  <CheckCircle2 className="h-3 w-3" /> {step.duration_ms}ms
                </span>
              ) : (
                <span className={`rounded-full px-2 py-0.5 text-[11px] ${running ? "animate-pulse bg-cyan-500/20 text-cyan-300" : "bg-slate-800 text-slate-400"}`}>
                  {running ? "Executing..." : "Standby"}
                </span>
              )}
            </div>
            <p className="text-xs leading-relaxed text-slate-300">{step.summary}</p>
          </motion.div>
        );
      })}
    </div>
  );
};
