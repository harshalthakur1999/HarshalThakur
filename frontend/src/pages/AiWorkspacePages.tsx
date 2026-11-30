import React, { useState } from "react";
import { motion } from "framer-motion";
import { Bot, GitBranch, Search, Send, Sparkles, User } from "lucide-react";
import { api } from "../api/client";
import { LangGraphFlow } from "../components/AnimatedPrimitives";

export const ChatbotPage: React.FC<{ notify: (msg: string) => void }> = ({ notify }) => {
  const [messages, setMessages] = useState<any[]>([
    {
      role: "assistant",
      content:
        "Welcome to HMT Enterprise AI Copilot! Ask me about your revenue trends, customer churn risk drivers, ML/PyTorch model performance, or insights from uploaded PDFs & spreadsheets.",
      orchestrator: "LangGraph + RAG Grounded",
    },
  ]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);

  const quickPrompts = [
    "Summarize Q4 financial performance & top region",
    "What drives customer churn and how do we reduce it?",
    "Compare ML vs PyTorch Deep Learning model insights",
    "What are the key Q1-Q4 AI roadmap priorities from the PDF?",
  ];

  const sendMessage = async (text?: string) => {
    const query = (text ?? input).trim();
    if (!query || busy) return;
    setMessages((prev) => [...prev, { role: "user", content: query }]);
    if (!text) setInput("");
    setBusy(true);
    try {
      const res = await api.sendChat(query);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.reply,
          citations: res.citations,
          evaluation: res.evaluation,
          orchestrator: res.orchestrator,
        },
      ]);
    } catch (err: any) {
      notify(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex h-[calc(100vh-11rem)] flex-col gap-4">
      <div className="glass-card flex flex-wrap items-center justify-between gap-2 rounded-2xl p-4">
        <div>
          <h2 className="text-lg font-bold text-white">Enterprise AI Chatbot Copilot</h2>
          <p className="text-xs text-slate-400">Grounded in Live Financial Telemetry, ML Insights & Vector RAG</p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {quickPrompts.map((q) => (
            <button
              key={q}
              onClick={() => sendMessage(q)}
              className="rounded-full border border-cyan-500/25 bg-cyan-500/10 px-3 py-1 text-[11px] text-cyan-200 transition hover:bg-cyan-500/20"
            >
              {q}
            </button>
          ))}
        </div>
      </div>

      <div className="glass-card flex-1 space-y-4 overflow-y-auto rounded-2xl p-5">
        {messages.map((m, idx) => (
          <motion.div
            key={idx}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            className={`flex gap-3 ${m.role === "user" ? "justify-end" : "justify-start"}`}
          >
            {m.role === "assistant" && (
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-500 to-indigo-600 text-white shadow-lg">
                <Bot className="h-4 w-4" />
              </div>
            )}
            <div
              className={`max-w-3xl rounded-2xl p-4 text-xs leading-relaxed ${
                m.role === "user"
                  ? "bg-gradient-to-r from-cyan-600 to-blue-600 text-white"
                  : "border border-slate-700/70 bg-slate-900/85 text-slate-200"
              }`}
            >
              <div className="whitespace-pre-wrap">{m.content}</div>
              {m.evaluation && (
                <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-800 pt-2 text-[10px] text-slate-400">
                  <span className="rounded bg-cyan-500/15 px-2 py-0.5 text-cyan-300">{m.orchestrator}</span>
                  <span>Grounding: {(m.evaluation.grounding_score * 100).toFixed(0)}%</span>
                  <span>Latency: {m.evaluation.latency_ms}ms</span>
                  <span>Citations: {m.evaluation.citations_used}</span>
                </div>
              )}
            </div>
            {m.role === "user" && (
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-slate-800 text-cyan-300">
                <User className="h-4 w-4" />
              </div>
            )}
          </motion.div>
        ))}
        {busy && (
          <div className="flex items-center gap-2 text-xs text-cyan-300">
            <Sparkles className="h-4 w-4 animate-spin" /> Synthesizing multi-agent enterprise response...
          </div>
        )}
      </div>

      <div className="glass-card flex items-center gap-2 rounded-2xl p-3">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && sendMessage()}
          placeholder="Ask HMT Copilot about revenue, churn predictions, RAG documents, or strategy..."
          className="flex-1 bg-transparent px-3 py-2 text-sm text-white placeholder-slate-500 focus:outline-none"
        />
        <button
          onClick={() => sendMessage()}
          disabled={busy}
          className="shimmer-btn flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold text-white"
        >
          <Send className="h-4 w-4" /> Send
        </button>
      </div>
    </div>
  );
};

export const RagSearchPage: React.FC<{ notify: (msg: string) => void }> = ({ notify }) => {
  const [query, setQuery] = useState("churn probability support tickets APAC growth");
  const [results, setResults] = useState<any[]>([]);
  const [backend, setBackend] = useState("FAISS IndexFlatIP");
  const [busy, setBusy] = useState(false);

  const runSearch = async () => {
    if (!query.trim()) return;
    setBusy(true);
    try {
      const res = await api.searchRAG(query, 5);
      setResults(res.results || []);
      setBackend(res.vector_backend || backend);
    } catch (err: any) {
      notify(err.message);
    } finally {
      setBusy(false);
    }
  };

  React.useEffect(() => {
    runSearch();
  }, []);

  return (
    <div className="space-y-6">
      <div className="glass-card rounded-2xl p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-xl font-bold text-white">RAG Semantic Vector Search</h2>
            <p className="text-xs text-slate-400">High-speed similarity retrieval across indexed PDFs, CSVs, and Excel workbooks</p>
          </div>
          <span className="rounded-full bg-violet-500/15 px-3 py-1 text-xs font-semibold text-violet-300">
            Engine: {backend}
          </span>
        </div>

        <div className="flex gap-2.5">
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && runSearch()}
            placeholder="Enter semantic search query..."
            className="flex-1 rounded-xl border border-slate-700 bg-slate-900/90 px-4 py-2.5 text-sm text-white focus:border-cyan-400 focus:outline-none"
          />
          <button
            onClick={runSearch}
            disabled={busy}
            className="shimmer-btn flex items-center gap-2 rounded-xl px-5 py-2.5 text-sm font-semibold text-white"
          >
            <Search className="h-4 w-4" /> {busy ? "Searching..." : "Search Vector DB"}
          </button>
        </div>
      </div>

      <div className="space-y-3">
        {results.map((r, idx) => (
          <motion.div
            key={`${r.chunk_id}-${idx}`}
            initial={{ opacity: 0, x: -12 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: idx * 0.07 }}
            className="glass-card glass-card-hover rounded-2xl p-4"
          >
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs">
                <span className="rounded-lg bg-cyan-500/20 px-2 py-0.5 font-semibold text-cyan-300">
                  #{idx + 1} · {r.source_name}
                </span>
                <span className="text-slate-400">Chunk {r.chunk_index} · {r.file_type.toUpperCase()}</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="h-2 w-24 overflow-hidden rounded-full bg-slate-800">
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${Math.min(100, Math.round(r.similarity * 100))}%` }}
                    className="h-full bg-gradient-to-r from-cyan-400 to-emerald-400"
                  />
                </div>
                <span className="font-mono text-xs font-bold text-emerald-400">
                  {(r.similarity * 100).toFixed(1)}%
                </span>
              </div>
            </div>
            <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-200">{r.content}</p>
          </motion.div>
        ))}
      </div>
    </div>
  );
};

export const AgentWorkflowPage: React.FC<{ notify: (msg: string) => void }> = ({ notify }) => {
  const [query, setQuery] = useState(
    "Analyze financial performance, ML churn risk drivers, and recommend top strategic business actions"
  );
  const [runData, setRunData] = useState<any>(null);
  const [busy, setBusy] = useState(false);

  const executeAgent = async () => {
    if (!query.trim()) return;
    setBusy(true);
    try {
      const res = await api.runAgent(query, "decision");
      setRunData(res);
      notify("LangGraph Multi-Agent Workflow executed!");
    } catch (err: any) {
      notify(err.message);
    } finally {
      setBusy(false);
    }
  };

  React.useEffect(() => {
    executeAgent();
  }, []);

  return (
    <div className="space-y-6">
      <div className="glass-card rounded-2xl p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-xl font-bold text-white">LangGraph AI Decision Agent</h2>
            <p className="text-xs text-slate-400">
              Stateful 6-Node Multi-Agent Pipeline: Router → Data Analyst → ML Strategist → RAG → Synthesizer → Guard
            </p>
          </div>
          <span className="flex items-center gap-1.5 rounded-full bg-emerald-500/15 px-3 py-1 text-xs font-semibold text-emerald-300">
            <GitBranch className="h-3.5 w-3.5" /> {runData?.orchestrator || "LangGraph StateGraph"}
          </span>
        </div>

        <div className="flex flex-col gap-3 sm:flex-row">
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="flex-1 rounded-xl border border-slate-700 bg-slate-900/90 px-4 py-2.5 text-sm text-white"
          />
          <button
            onClick={executeAgent}
            disabled={busy}
            className="shimmer-btn flex items-center justify-center gap-2 rounded-xl px-5 py-2.5 text-sm font-semibold text-white"
          >
            <Sparkles className="h-4 w-4" /> {busy ? "Executing Graph..." : "Run LangGraph"}
          </button>
        </div>
      </div>

      {/* Animated Node Trace */}
      <LangGraphFlow trace={runData?.trace || []} running={busy} />

      {/* Final Synthesis + Strategic Recommendations */}
      {runData && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div className="glass-card rounded-2xl p-5">
            <h3 className="mb-2 text-sm font-semibold text-white">Agent Executive Synthesis</h3>
            <div className="whitespace-pre-wrap rounded-xl bg-slate-900/80 p-4 text-xs leading-relaxed text-slate-200">
              {runData.answer}
            </div>
          </div>

          <div className="glass-card rounded-2xl p-5">
            <h3 className="mb-3 text-sm font-semibold text-white">Actionable Decision Intelligence</h3>
            <div className="space-y-3">
              {(runData.recommendations || []).map((r: any) => (
                <div key={r.title} className="rounded-xl border border-cyan-500/20 bg-slate-900/75 p-3.5 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-white">{r.title}</span>
                    <span className="rounded-full bg-cyan-500/15 px-2 py-0.5 text-[10px] font-bold text-cyan-300">
                      {r.priority}
                    </span>
                  </div>
                  <p className="mt-1 text-slate-400">{r.rationale}</p>
                  <div className="mt-1.5 font-medium text-emerald-400">{r.impact}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
