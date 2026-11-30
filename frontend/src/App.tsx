import React, { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  BarChart3,
  Bot,
  BrainCircuit,
  Cpu,
  Database,
  FileText,
  GitBranch,
  LayoutDashboard,
  Search,
  Settings,
  Sparkles,
} from "lucide-react";
import { api } from "./api/client";
import { NeuralBackground } from "./components/AnimatedPrimitives";
import { OverviewPage } from "./pages/OverviewPage";
import { DataIntelligencePage } from "./pages/DataIntelligencePage";
import { MLPredictionsPage } from "./pages/MLPredictionsPage";
import { DeepLearningPage } from "./pages/DeepLearningPage";
import { DocumentIntelligencePage } from "./pages/DocumentIntelligencePage";
import { AgentWorkflowPage, ChatbotPage, RagSearchPage } from "./pages/AiWorkspacePages";
import { ModelPerformancePage, SettingsPage } from "./pages/GovernancePages";

const NAV_ITEMS = [
  { id: "overview", label: "Overview Dashboard", icon: LayoutDashboard },
  { id: "data", label: "Data Intelligence", icon: Database },
  { id: "ml", label: "ML Predictions", icon: BrainCircuit },
  { id: "dl", label: "Deep Learning", icon: Cpu },
  { id: "docs", label: "Document Intelligence", icon: FileText },
  { id: "chatbot", label: "AI Chatbot", icon: Bot },
  { id: "rag", label: "RAG Search", icon: Search },
  { id: "agent", label: "AI Agent", icon: GitBranch },
  { id: "performance", label: "Model Performance", icon: BarChart3 },
  { id: "settings", label: "Settings", icon: Settings },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [overview, setOverview] = useState<any>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const notify = useCallback((msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(null), 3600);
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const data = await api.getOverview();
      setOverview(data);
    } catch (err: any) {
      notify(err.message || "Failed to load platform telemetry");
    } finally {
      setLoading(false);
    }
  }, [notify]);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  return (
    <div className="cyber-grid relative min-h-screen bg-[#050814] text-slate-100">
      <NeuralBackground />

      <div className="relative z-10 flex min-h-screen flex-col lg:flex-row">
        {/* Animated Sidebar */}
        <aside className="glass-card w-full shrink-0 border-b border-cyan-500/15 p-4 lg:w-64 lg:border-b-0 lg:border-r">
          <div className="mb-6 flex items-center gap-3 px-2">
            <motion.div
              animate={{ rotate: [0, 8, -8, 0] }}
              transition={{ duration: 5, repeat: Infinity }}
              className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 via-blue-500 to-violet-600 text-white shadow-[0_0_20px_rgba(34,211,238,0.45)]"
            >
              <Sparkles className="h-5 w-5" />
            </motion.div>
            <div>
              <div className="text-sm font-extrabold tracking-tight text-white">HMT ENTERPRISE</div>
              <div className="text-[10px] font-medium uppercase tracking-widest text-cyan-400">
                AI Decision Platform
              </div>
            </div>
          </div>

          <nav className="flex flex-row gap-1 overflow-x-auto pb-2 lg:flex-col lg:overflow-visible lg:pb-0">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id)}
                  className={`relative flex shrink-0 items-center gap-3 rounded-xl px-3 py-2.5 text-left text-xs font-medium transition ${
                    isActive ? "text-white" : "text-slate-400 hover:bg-slate-800/50 hover:text-slate-200"
                  }`}
                >
                  {isActive && (
                    <motion.div
                      layoutId="activeNavPill"
                      transition={{ type: "spring", stiffness: 360, damping: 28 }}
                      className="absolute inset-0 rounded-xl border border-cyan-400/40 bg-gradient-to-r from-cyan-500/20 to-indigo-500/20 shadow-[0_0_16px_rgba(34,211,238,0.18)]"
                    />
                  )}
                  <Icon className={`relative z-10 h-4 w-4 ${isActive ? "text-cyan-300" : ""}`} />
                  <span className="relative z-10">{item.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="mt-6 hidden rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-[11px] lg:block">
            <div className="flex items-center justify-between text-slate-400">
              <span>System Status</span>
              <span className="flex items-center gap-1 text-emerald-400">
                <Activity className="h-3 w-3 animate-pulse" /> Online
              </span>
            </div>
            <div className="mt-1.5 truncate text-slate-300">
              Dataset: {overview?.health?.dataset_loaded || "Loading..."}
            </div>
            <div className="truncate text-cyan-400">
              {overview?.health?.vector_backend || "FAISS Index"}
            </div>
          </div>
        </aside>

        {/* Main Workspace */}
        <main className="flex-1 p-4 md:p-6 lg:p-8">
          {loading ? (
            <div className="flex h-80 flex-col items-center justify-center gap-3">
              <div className="h-10 w-10 animate-spin rounded-full border-2 border-cyan-400 border-t-transparent" />
              <p className="text-sm text-cyan-300">Bootstrapping HMT AI Engines...</p>
            </div>
          ) : (
            <AnimatePresence mode="wait">
              <motion.div
                key={activeTab}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -8 }}
                transition={{ duration: 0.22 }}
              >
                {activeTab === "overview" && <OverviewPage overview={overview} onNavigate={setActiveTab} />}
                {activeTab === "data" && (
                  <DataIntelligencePage
                    profile={overview?.profile}
                    financials={overview?.financials}
                    onRefresh={refreshAll}
                    notify={notify}
                  />
                )}
                {activeTab === "ml" && (
                  <MLPredictionsPage
                    profile={overview?.profile}
                    initialMl={overview?.ml_metadata}
                    onRefresh={refreshAll}
                    notify={notify}
                  />
                )}
                {activeTab === "dl" && (
                  <DeepLearningPage
                    profile={overview?.profile}
                    initialDl={overview?.dl_report}
                    onRefresh={refreshAll}
                    notify={notify}
                  />
                )}
                {activeTab === "docs" && (
                  <DocumentIntelligencePage
                    ragInventory={overview?.rag_inventory}
                    initialNlp={overview?.last_nlp}
                    onRefresh={refreshAll}
                    notify={notify}
                  />
                )}
                {activeTab === "chatbot" && <ChatbotPage notify={notify} />}
                {activeTab === "rag" && <RagSearchPage notify={notify} />}
                {activeTab === "agent" && <AgentWorkflowPage notify={notify} />}
                {activeTab === "performance" && <ModelPerformancePage notify={notify} />}
                {activeTab === "settings" && <SettingsPage onRefresh={refreshAll} notify={notify} />}
              </motion.div>
            </AnimatePresence>
          )}
        </main>
      </div>

      {/* Animated Toast Notification */}
      <AnimatePresence>
        {toast && (
          <motion.div
            initial={{ opacity: 0, y: 24, scale: 0.95 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 16 }}
            className="fixed bottom-5 right-5 z-50 rounded-xl border border-cyan-400/40 bg-slate-900/95 px-4 py-3 text-xs font-medium text-cyan-200 shadow-2xl backdrop-blur-lg"
          >
            {toast}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
