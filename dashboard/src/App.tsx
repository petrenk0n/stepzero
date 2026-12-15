import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ConfigDiff } from "@/components/ConfigDiff";
import { DocsViewer } from "@/components/DocsViewer";
import { GpuBar } from "@/components/GpuBar";
import { InfoTip } from "@/components/InfoTip";
import { RunnerContext, type RunnerContextValue } from "@/components/LessonRunner";
import { LogViewer } from "@/components/LogViewer";
import { MetricChart } from "@/components/MetricChart";
import { NewRunModal } from "@/components/NewRunModal";
import { RolloutViewer } from "@/components/RolloutViewer";
import { RunsSidebar } from "@/components/RunsSidebar";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import {
  type ChartSpec,
  formatCompact,
  formatMetric,
  GROUP_LABELS,
  initialSelection,
  KNOWN_CHARTS,
  type MetricGroup,
  RUN_PALETTE,
} from "@/lib/format";
import type { DocEntry, GpuStatus, JobRecord, JobsSnapshot, RunDetail, RunSummary } from "@/lib/types";
import { cn } from "@/lib/utils";

type ViewTab = "metrics" | "rollouts" | "logs" | "config" | "wiki";

// The server sends hardware readings every 2 seconds; keep the last two minutes for the header.
const GPU_HISTORY = 60;

const GROUP_ORDER: MetricGroup[] = ["objective", "eval", "rl", "safety", "system"];
const TABS: { id: ViewTab; label: string; info: string }[] = [
  {
    id: "metrics",
    label: "Metrics",
    info: "Live scalar curves from your training runs (loss, gradient norm, throughput, MFU, VRAM). Click multiple runs in the sidebar to overlay them.",
  },
  {
    id: "rollouts",
    label: "Rollouts",
    info: "Try your trained model on your own prompts, and read the text samples and multi-turn episodes each run logged during evaluation, including rewards and masked (−100) turns.",
  },
  {
    id: "logs",
    label: "Logs",
    info: "Monospace stdout lines streamed from each run's train.log, with instant grep filtering and spike highlights.",
  },
  {
    id: "config",
    label: "Config",
    info: "Side-by-side table of model architecture, optimizer, and training hyperparameters across selected runs to verify exact ablation diffs.",
  },
  {
    id: "wiki",
    label: "Labs",
    info: "Interactive visual lessons with diagrams, live sliders, your experiment notebook, and the plain-English glossary from docs/.",
  },
];

export function App() {
  const [dark, setDark] = useState<boolean>(() => {
    const saved = localStorage.getItem("stepzero-theme");
    if (saved) return saved === "dark";
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  });
  const [activeTab, setActiveTab] = useState<ViewTab>(() => {
    const param = new URLSearchParams(window.location.search).get("tab");
    const saved = localStorage.getItem("stepzero-tab");
    const raw = param ?? saved;
    if (raw === "labs" || raw === "wiki") return "wiki";
    if (raw === "rollouts" || raw === "logs" || raw === "config" || raw === "metrics") {
      return raw;
    }
    return "metrics";
  });
  const [gpu, setGpu] = useState<GpuStatus | null>(null);
  const [gpuHistory, setGpuHistory] = useState<GpuStatus[]>([]);
  const [connected, setConnected] = useState(false);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [docs, setDocs] = useState<DocEntry[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [details, setDetails] = useState<Record<string, RunDetail>>({});
  const [xMode, setXMode] = useState<"step" | "tokens" | "wall_time">("step");
  const [smoothing, setSmoothing] = useState<number>(0.6);
  const [logScale, setLogScale] = useState<boolean>(false);
  const [expandedKey, setExpandedKey] = useState<string | null>(null);
  const [mobileSidebar, setMobileSidebar] = useState<boolean>(false);
  const [newRunOpen, setNewRunOpen] = useState<boolean>(false);
  const [jobsSnapshot, setJobsSnapshot] = useState<JobsSnapshot>({
    readOnly: true,
    activeJobId: null,
    jobs: [],
  });
  const initializedRef = useRef(false);
  const pendingOpenJobIdRef = useRef<string | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("stepzero-theme", dark ? "dark" : "light");
  }, [dark]);

  useEffect(() => {
    const slug = activeTab === "wiki" ? "labs" : activeTab;
    localStorage.setItem("stepzero-tab", slug);
    const url = new URL(window.location.href);
    if (slug === "metrics") url.searchParams.delete("tab");
    else url.searchParams.set("tab", slug);
    window.history.replaceState(null, "", url.toString());
  }, [activeTab]);

  const fetchRunDetail = useCallback(async (id: string) => {
    const res = await fetch(`/api/runs/${encodeURIComponent(id)}`);
    if (!res.ok) return;
    const detail = (await res.json()) as RunDetail;
    setDetails((prev) => ({ ...prev, [id]: detail }));
  }, []);

  const fetchRuns = useCallback(async () => {
    const res = await fetch("/api/runs");
    if (!res.ok) return;
    const payload = (await res.json()) as { runs: RunSummary[] };
    setRuns(payload.runs);

    if (!initializedRef.current && payload.runs.length > 0) {
      initializedRef.current = true;
      setSelectedIds(initialSelection(payload.runs, localStorage.getItem("stepzero-runs")));
    }
  }, []);

  useEffect(() => {
    // Not before the first load, or the empty starting state would overwrite the saved one.
    if (initializedRef.current) localStorage.setItem("stepzero-runs", JSON.stringify(selectedIds));
  }, [selectedIds]);

  useEffect(() => {
    fetchRuns();
    fetch("/api/docs")
      .then((r) => r.json())
      .then((data) => setDocs((data as { docs: DocEntry[] }).docs ?? []))
      .catch(() => {});
    fetch("/api/gpu")
      .then((r) => r.json())
      .then((data) => setGpu(data as GpuStatus))
      .catch(() => {});
    fetch("/api/jobs")
      .then((r) => r.json())
      .then((data) => setJobsSnapshot(data as JobsSnapshot))
      .catch(() => {});

    const es = new EventSource("/api/stream");
    es.onopen = () => setConnected(true);
    es.onerror = () => setConnected(false);
    es.addEventListener("gpu", (evt) => {
      try {
        const next = JSON.parse((evt as MessageEvent).data) as GpuStatus;
        setGpu(next);
        setGpuHistory((prev) => [...prev.slice(-(GPU_HISTORY - 1)), next]);
        setConnected(true);
      } catch {
        // ignore
      }
    });
    es.addEventListener("jobs", (evt) => {
      try {
        setJobsSnapshot(JSON.parse((evt as MessageEvent).data) as JobsSnapshot);
      } catch {
        // ignore
      }
    });
    es.addEventListener("runs", () => {
      fetchRuns();
    });
    return () => es.close();
  }, [fetchRuns]);

  useEffect(() => {
    for (const id of selectedIds) {
      fetchRunDetail(id);
    }
  }, [selectedIds, runs, fetchRunDetail]);

  const colorMap = useMemo(() => {
    const map: Record<string, string> = {};
    runs.forEach((r, idx) => {
      map[r.meta.id] = RUN_PALETTE[idx % RUN_PALETTE.length];
    });
    return map;
  }, [runs]);

  const selectedDetails = useMemo(
    () => selectedIds.map((id) => details[id]).filter((d): d is RunDetail => Boolean(d)),
    [selectedIds, details],
  );

  const groupedCharts = useMemo(() => {
    const presentKeys = new Set<string>();
    for (const run of selectedDetails) {
      for (const pt of run.metrics) {
        for (const [k, v] of Object.entries(pt)) {
          if (
            k !== "step" &&
            k !== "tokens" &&
            k !== "wall_time" &&
            k !== "ts" &&
            typeof v === "number"
          ) {
            presentKeys.add(k);
          }
        }
      }
    }
    const known = KNOWN_CHARTS.filter((c) => presentKeys.has(c.key));
    const knownKeys = new Set(known.map((c) => c.key));
    const extras: ChartSpec[] = Array.from(presentKeys)
      .filter((k) => !knownKeys.has(k))
      .sort()
      .map((k) => ({
        key: k,
        title: k.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase()),
        group: "objective",
      }));

    const all = [...known, ...extras];
    return GROUP_ORDER.map((group) => ({
      group,
      label: GROUP_LABELS[group],
      specs: all.filter((c) => c.group === group),
    })).filter((section) => section.specs.length > 0);
  }, [selectedDetails]);

  const primaryRun = selectedDetails[0] ?? null;
  const compareRun = selectedDetails[1] ?? null;
  const primaryLatest = primaryRun?.metrics.at(-1) ?? null;
  const compareLatest = compareRun?.metrics.at(-1) ?? null;

  const primaryValLoss = useMemo(
    () =>
      [...(primaryRun?.metrics ?? [])]
        .reverse()
        .find((m) => typeof m.val_loss === "number")?.val_loss,
    [primaryRun],
  );

  const lossDelta =
    primaryLatest?.loss !== undefined &&
    compareLatest?.loss !== undefined &&
    primaryLatest.reward === undefined
      ? primaryLatest.loss - compareLatest.loss
      : null;

  const toggleRun = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id],
    );
  };

  const soloRun = (id: string) => setSelectedIds([id]);

  const deleteRun = useCallback(async (id: string) => {
    const res = await fetch(`/api/runs/${encodeURIComponent(id)}`, {
      method: "DELETE",
      signal: AbortSignal.timeout(8000),
    });
    if (!res.ok) throw new Error(`Delete failed (${res.status})`);
    const payload = (await res.json()) as { runs?: RunSummary[] };
    setSelectedIds((prev) => prev.filter((x) => x !== id));
    setDetails((prev) => {
      const next = { ...prev };
      delete next[id];
      return next;
    });
    if (payload.runs) setRuns(payload.runs);
  }, []);

  const openRun = useCallback((runId: string) => {
    setSelectedIds((prev) => (prev.includes(runId) ? prev : [runId, ...prev.slice(0, 3)]));
    setActiveTab("metrics");
    setMobileSidebar(false);
  }, []);

  const startJob = useCallback(async (payload: Record<string, unknown>): Promise<JobRecord> => {
    const res = await fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = (await res.json()) as { job?: JobRecord; snapshot?: JobsSnapshot; error?: string };
    if (!res.ok || !data.job) {
      throw new Error(data.error ?? `Request failed (${res.status})`);
    }
    if (data.snapshot) setJobsSnapshot(data.snapshot);
    return data.job;
  }, []);

  const stopJob = useCallback(async (id: string): Promise<void> => {
    const res = await fetch(`/api/jobs/${encodeURIComponent(id)}/stop`, { method: "POST" });
    if (!res.ok) return;
    const data = (await res.json()) as { snapshot?: JobsSnapshot };
    if (data.snapshot) setJobsSnapshot(data.snapshot);
  }, []);

  useEffect(() => {
    const targetId = pendingOpenJobIdRef.current;
    if (!targetId) return;
    const job = jobsSnapshot.jobs.find((j) => j.id === targetId);
    if (!job) return;
    if (job.runId) {
      pendingOpenJobIdRef.current = null;
      fetchRuns();
      openRun(job.runId);
    } else if (job.status !== "running") {
      pendingOpenJobIdRef.current = null;
    }
  }, [jobsSnapshot, fetchRuns, openRun]);

  const activeJob = useMemo(
    () => jobsSnapshot.jobs.find((j) => j.id === jobsSnapshot.activeJobId) ?? null,
    [jobsSnapshot],
  );

  const gpuMemGb = gpu?.available ? gpu.memTotalGb : null;
  const defaultPreset: "tiny" | "small" | "medium" =
    gpuMemGb !== null && gpuMemGb >= 18 ? "small" : "tiny";

  const runnerContext = useMemo<RunnerContextValue>(
    () => ({
      snapshot: jobsSnapshot,
      defaultPreset,
      gpuMemGb,
      startJob,
      stopJob,
      openRun,
    }),
    [jobsSnapshot, defaultPreset, gpuMemGb, startJob, stopJob, openRun],
  );

  return (
    <div className="min-h-screen bg-background text-foreground">
      <GpuBar
        gpu={gpu}
        history={gpuHistory}
        connected={connected}
        dark={dark}
        onToggleTheme={() => setDark((d) => !d)}
        onOpenSidebar={() => setMobileSidebar(true)}
      />

      <div className="flex min-h-[calc(100vh-3.5rem)]">
        <RunsSidebar
          runs={runs}
          selectedIds={selectedIds}
          colorMap={colorMap}
          readOnly={jobsSnapshot.readOnly}
          activeJob={activeJob}
          onToggleRun={toggleRun}
          onSoloRun={soloRun}
          onDeleteRun={deleteRun}
          onNewRun={() => setNewRunOpen(true)}
          onStopJob={stopJob}
          onOpenRun={openRun}
          openMobile={mobileSidebar}
          onCloseMobile={() => setMobileSidebar(false)}
        />

        <main className="min-w-0 flex-1">
          <nav
            className="no-scrollbar sticky top-14 z-20 overflow-x-auto overflow-y-hidden border-b border-border bg-background/95 backdrop-blur-md"
            aria-label="Sections"
          >
            {/* Same max width and side padding as the page below; -mx-3 cancels the tabs' own
                padding so the first label lines up with the content's left edge. */}
            <div className="mx-auto flex h-12 max-w-[1360px] items-stretch px-4 sm:px-6 lg:px-8">
              <div className="-mx-3 flex items-stretch">
            {TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={cn(
                    "relative flex shrink-0 items-center px-1 text-[14px] transition-colors",
                    active ? "text-foreground" : "text-muted-foreground hover:text-foreground",
                  )}
                >
                  <span className="inline-flex items-center gap-1.5 rounded-md px-2 py-1.5 transition-colors hover:bg-accent">
                    <span>{tab.label}</span>
                    <InfoTip text={tab.info} side="bottom" />
                  </span>
                  {active && (
                    <span className="absolute inset-x-3 bottom-0 h-0.5 rounded-full bg-foreground" />
                  )}
                </button>
              );
            })}
              </div>
            </div>
          </nav>

          <div className="mx-auto max-w-[1360px] px-4 py-8 sm:px-6 lg:px-8">
            <div className="space-y-8">
              {activeTab !== "wiki" && selectedDetails.length > 0 && (
                <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-4">
                  <div className="min-w-0">
                    <h1 className="text-[28px] leading-tight font-semibold tracking-[-0.04em]">
                      {selectedDetails.length === 1
                        ? primaryRun?.meta.name
                        : `${selectedDetails.length} runs`}
                    </h1>
                    <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-[13px] text-muted-foreground">
                      {selectedDetails.map((r) => (
                        <span key={r.meta.id} className="inline-flex items-center gap-2">
                          <span
                            className="h-2 w-2 rounded-full"
                            style={{ backgroundColor: colorMap[r.meta.id] }}
                          />
                          <span className="text-foreground">{r.meta.name}</span>
                          {r.meta.git_sha && (
                            <span className="font-mono text-[12px]">{r.meta.git_sha}</span>
                          )}
                        </span>
                      ))}
                    </div>
                  </div>

                  {activeTab === "metrics" && (
                    <div className="flex flex-wrap items-center gap-5 text-[13px] text-muted-foreground">
                      <div className="inline-flex h-8 items-center rounded-md border border-border p-[3px]">
                        {(["step", "tokens", "wall_time"] as const).map((mode) => (
                          <button
                            key={mode}
                            type="button"
                            onClick={() => setXMode(mode)}
                            className={cn(
                              "h-full rounded-[4px] px-2.5 text-[13px] transition-colors",
                              xMode === mode
                                ? "bg-secondary text-foreground"
                                : "hover:text-foreground",
                            )}
                          >
                            {mode === "wall_time" ? "Time" : mode === "tokens" ? "Tokens" : "Step"}
                          </button>
                        ))}
                      </div>

                      <div className="flex items-center gap-2.5">
                        <span>Smoothing</span>
                        <Slider
                          value={[Math.round(smoothing * 100)]}
                          onValueChange={([v]) => setSmoothing((v ?? 0) / 100)}
                          max={95}
                          step={5}
                          className="w-24"
                        />
                        <span className="w-8 text-right font-mono text-[12px] text-foreground tabular-nums">
                          {smoothing.toFixed(2)}
                        </span>
                      </div>

                      <label className="flex cursor-pointer items-center gap-2">
                        <span>Log scale</span>
                        <Switch checked={logScale} onCheckedChange={setLogScale} />
                      </label>
                    </div>
                  )}
                </div>
              )}

              {activeTab === "wiki" ? (
                <RunnerContext.Provider value={runnerContext}>
                  <DocsViewer docs={docs} dark={dark} />
                </RunnerContext.Provider>
              ) : selectedDetails.length === 0 ? (
                <div className="mx-auto mt-16 max-w-sm rounded-xl border border-dashed border-border px-8 py-12 text-center">
                  <h2 className="text-[16px] font-semibold tracking-[-0.02em]">No runs selected</h2>
                  <p className="mt-2 text-[14px] text-muted-foreground">
                    Pick one or more runs on the left to see their curves, samples, logs, and
                    config side by side.
                  </p>
                </div>
              ) : (
                <>
                  {activeTab === "metrics" && (
                    <div className="space-y-10">
                      {selectedDetails.some(
                        (r) => r.meta.status === "running" && r.metrics.length === 0,
                      ) && (
                        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-card px-5 py-3.5 text-[13px]">
                          <div className="flex items-center gap-2.5">
                            <span className="h-2 w-2 shrink-0 animate-pulse rounded-full bg-good" />
                            <span className="text-foreground">
                              Starting up (loading token shard and compiling model) — curves appear
                              automatically after step 1.
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => setActiveTab("logs")}
                            className="shrink-0 rounded-md border border-border bg-background px-3 py-1 text-[12px] font-medium text-foreground transition-colors hover:bg-secondary"
                          >
                            View logs
                          </button>
                        </div>
                      )}

                      <div className="grid grid-cols-2 overflow-hidden rounded-xl border border-border bg-card sm:grid-cols-4 [&>*]:border-border [&>*:nth-child(2n)]:border-l sm:[&>*:not(:first-child)]:border-l [&>*:nth-child(n+3)]:border-t sm:[&>*:nth-child(n+3)]:border-t-0">
                        <StatTile
                          label={
                            primaryLatest?.reward !== undefined ? "Verifier reward" : "Training loss"
                          }
                          value={
                            primaryLatest?.reward !== undefined
                              ? formatMetric(primaryLatest.reward, "reward")
                              : formatMetric(primaryLatest?.loss, "loss")
                          }
                          delta={
                            lossDelta !== null
                              ? {
                                  text: `${lossDelta >= 0 ? "+" : ""}${lossDelta.toFixed(3)}`,
                                  good: lossDelta < 0,
                                }
                              : undefined
                          }
                          sub={
                            primaryRun
                              ? `${primaryRun.meta.name} · step ${formatCompact(primaryLatest?.step, 1)}`
                              : "—"
                          }
                        />
                        <StatTile
                          label={primaryLatest?.kl !== undefined ? "KL divergence" : "Validation loss"}
                          value={
                            primaryLatest?.kl !== undefined
                              ? formatMetric(primaryLatest.kl, "kl")
                              : formatMetric(primaryValLoss, "val_loss")
                          }
                          sub={
                            primaryLatest?.entropy !== undefined
                              ? `entropy ${formatMetric(primaryLatest.entropy)}`
                              : "held-out eval"
                          }
                        />
                        <StatTile
                          label="Throughput"
                          value={formatMetric(primaryLatest?.tok_per_sec, "tok_per_sec")}
                          sub={
                            primaryLatest?.mfu !== undefined
                              ? `${primaryLatest.mfu.toFixed(1)}% MFU`
                              : "tokens / sec"
                          }
                        />
                        <StatTile
                          label="Peak VRAM"
                          value={formatMetric(primaryLatest?.vram_gb, "vram_gb")}
                          sub={
                            primaryLatest?.tokens !== undefined
                              ? `${formatCompact(primaryLatest.tokens, 2)} tokens seen`
                              : "GPU allocation"
                          }
                        />
                      </div>

                      {/* Grouped metric sections */}
                      {groupedCharts.map((section) => (
                        <section key={section.group} className="space-y-3">
                          <h2 className="text-[14px] font-medium">{section.label}</h2>
                          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                            {section.specs.map((spec) => (
                              <MetricChart
                                key={spec.key}
                                spec={spec}
                                runs={selectedDetails}
                                colorMap={colorMap}
                                xMode={xMode}
                                smoothing={smoothing}
                                logScale={logScale}
                                expanded={expandedKey === spec.key}
                                onToggleExpand={() =>
                                  setExpandedKey((prev) => (prev === spec.key ? null : spec.key))
                                }
                              />
                            ))}
                          </div>
                        </section>
                      ))}
                    </div>
                  )}

                  {activeTab === "rollouts" && (
                    <RolloutViewer
                      runs={selectedDetails}
                      colorMap={colorMap}
                      readOnly={jobsSnapshot.readOnly}
                    />
                  )}

                  {activeTab === "logs" && (
                    <LogViewer runs={selectedDetails} colorMap={colorMap} />
                  )}

                  {activeTab === "config" && (
                    <ConfigDiff runs={selectedDetails} colorMap={colorMap} />
                  )}
                </>
              )}
            </div>
          </div>
        </main>
      </div>

      <NewRunModal
        open={newRunOpen}
        defaultPreset={defaultPreset}
        gpuMemGb={gpuMemGb}
        busy={Boolean(activeJob)}
        onClose={() => setNewRunOpen(false)}
        onLaunch={async (payload) => {
          const job = await startJob(payload);
          pendingOpenJobIdRef.current = job.id;
        }}
      />
    </div>
  );
}

function StatTile({
  label,
  value,
  delta,
  sub,
}: {
  label: string;
  value: string;
  delta?: { text: string; good: boolean };
  sub: string;
}) {
  return (
    <div className="min-w-0 px-5 py-4">
      <div className="text-[13px] text-muted-foreground">{label}</div>
      <div className="mt-2 flex items-baseline gap-2">
        <span className="text-[26px] leading-none font-semibold tracking-[-0.04em] tabular-nums">
          {value}
        </span>
        {delta && (
          <span
            className={cn(
              "font-mono text-[12px] tabular-nums",
              delta.good ? "text-good" : "text-destructive",
            )}
          >
            {delta.text}
          </span>
        )}
      </div>
      <div className="mt-2 truncate text-[13px] text-muted-foreground">{sub}</div>
    </div>
  );
}

export default App;
