import { Plus, Search, Square, Trash2, X } from "lucide-react";
import { useMemo, useState } from "react";
import { formatCompact, formatRelativeTime } from "@/lib/format";
import type { JobRecord, RunSummary } from "@/lib/types";
import { cn } from "@/lib/utils";

interface RunsSidebarProps {
  runs: RunSummary[];
  selectedIds: string[];
  colorMap: Record<string, string>;
  readOnly: boolean;
  activeJob: JobRecord | null;
  onToggleRun: (id: string) => void;
  onSoloRun: (id: string) => void;
  onDeleteRun: (id: string) => Promise<void>;
  onNewRun: () => void;
  onStopJob: (id: string) => void;
  onOpenRun: (runId: string) => void;
  openMobile: boolean;
  onCloseMobile: () => void;
}

export function RunsSidebar({
  runs,
  selectedIds,
  colorMap,
  readOnly,
  activeJob,
  onToggleRun,
  onSoloRun,
  onDeleteRun,
  onNewRun,
  onStopJob,
  onOpenRun,
  openMobile,
  onCloseMobile,
}: RunsSidebarProps) {
  const [query, setQuery] = useState("");
  const [typeFilter, setTypeFilter] = useState<string>("all");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const types = useMemo(() => {
    const set = new Set(runs.map((r) => r.meta.type));
    return ["all", ...Array.from(set)];
  }, [runs]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return runs.filter((r) => {
      if (typeFilter !== "all" && r.meta.type !== typeFilter) return false;
      if (!q) return true;
      return (
        r.meta.name.toLowerCase().includes(q) ||
        r.meta.tags.some((t) => t.toLowerCase().includes(q)) ||
        r.meta.type.toLowerCase().includes(q)
      );
    });
  }, [runs, query, typeFilter]);

  const body = (
    <div className="flex h-full flex-col bg-sidebar">
      <div className="flex items-center justify-between px-4 pt-4 pb-3">
        <div className="flex items-baseline gap-2">
          <span className="text-[14px] font-medium">Runs</span>
          <span className="text-[12px] text-muted-foreground tabular-nums">
            {selectedIds.length} selected
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          {!readOnly && (
            <button
              type="button"
              onClick={onNewRun}
              disabled={Boolean(activeJob)}
              title={activeJob ? "A job is already running" : "Launch a local training run"}
              className="inline-flex h-7 items-center gap-1 rounded-md border border-border bg-background px-2 text-[12px] font-medium text-foreground transition-colors hover:bg-secondary disabled:cursor-not-allowed disabled:opacity-45"
            >
              <Plus className="h-3.5 w-3.5" />
              <span>New</span>
            </button>
          )}
          <button
            type="button"
            onClick={onCloseMobile}
            className="text-muted-foreground hover:text-foreground lg:hidden"
            aria-label="Close sidebar"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {activeJob && (
        <div className="mx-3 mb-2.5 flex items-center justify-between gap-1.5 rounded-md border border-good/30 bg-good/10 px-2.5 py-2 text-[12px]">
          <div className="flex min-w-0 items-center gap-2">
            <span className="h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-good" />
            <span className="truncate font-mono text-[11.5px] text-foreground">
              {activeJob.label}
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-1">
            {activeJob.runId && (
              <button
                type="button"
                onClick={() => onOpenRun(activeJob.runId!)}
                title="View live run in dashboard"
                className="rounded border border-border bg-background px-1.5 py-0.5 font-mono text-[11px] font-medium text-foreground transition-colors hover:bg-secondary"
              >
                View
              </button>
            )}
            <button
              type="button"
              onClick={() => onStopJob(activeJob.id)}
              title="Stop running job"
              className="inline-flex items-center gap-1 rounded border border-border bg-background px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground transition-colors hover:text-destructive"
            >
              <Square className="h-2.5 w-2.5 fill-current" />
              <span>Stop</span>
            </button>
          </div>
        </div>
      )}

      {/* Search + type pills */}
      <div className="space-y-2.5 px-3 pb-3">
        <div className="flex h-9 items-center gap-2 rounded-md border border-border bg-background px-3 transition-shadow focus-within:border-input focus-within:ring-2 focus-within:ring-ring">
          <Search className="h-4 w-4 shrink-0 text-muted-foreground" />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search runs"
            className="w-full bg-transparent text-[13px] text-foreground placeholder:text-muted-foreground focus:outline-none"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              className="text-muted-foreground hover:text-foreground"
            >
              <X className="h-3 w-3" />
            </button>
          )}
        </div>

        {types.length > 2 && (
          <div className="flex flex-wrap gap-1">
            {types.map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => setTypeFilter(t)}
                className={cn(
                  "h-7 rounded-md px-2.5 text-[12px] font-medium transition-colors",
                  typeFilter === t
                    ? "bg-secondary text-foreground"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                {t === "all"
                  ? "All"
                  : t === "pretrain"
                    ? "Pretrain"
                    : t === "safety"
                      ? "Safety"
                      : t.toUpperCase()}
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="min-w-0 flex-1 overflow-y-auto px-2 pb-4">
        <div className="space-y-0.5">
          {filtered.length === 0 ? (
            <div className="px-2 py-6 text-center text-[13px] text-muted-foreground">
              No matching runs
            </div>
          ) : (
            filtered.map((run) => {
              const selected = selectedIds.includes(run.meta.id);
              const color = colorMap[run.meta.id] ?? "var(--muted-foreground)";
              const isRunning = run.meta.status === "running";
              const metric =
                run.bestReward !== null
                  ? { label: "reward", value: run.bestReward.toFixed(2) }
                  : run.bestLoss !== null
                    ? { label: "loss", value: run.bestLoss.toFixed(2) }
                    : null;

              const canDelete =
                !readOnly && !isRunning && activeJob?.runId !== run.meta.id;
              const confirming = confirmDeleteId === run.meta.id;

              if (confirming) {
                return (
                  <div
                    key={run.meta.id}
                    className="space-y-2 rounded-md border border-destructive/30 bg-destructive/10 px-2.5 py-2 text-[12px]"
                  >
                    <div className="truncate font-medium text-foreground">
                      Delete {run.meta.name}?
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={deletingId === run.meta.id}
                        onClick={async () => {
                          setDeletingId(run.meta.id);
                          try {
                            await onDeleteRun(run.meta.id);
                            setConfirmDeleteId(null);
                          } catch {
                            // Keep confirmation open if offline/failed
                          } finally {
                            setDeletingId(null);
                          }
                        }}
                        className="rounded bg-destructive px-2.5 py-1 text-[11.5px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-50"
                      >
                        {deletingId === run.meta.id ? "Deleting…" : "Delete"}
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(null)}
                        className="rounded border border-border bg-background px-2.5 py-1 text-[11.5px] text-muted-foreground hover:text-foreground"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                );
              }

              return (
                <div
                  key={run.meta.id}
                  className={cn(
                    "group relative flex items-start rounded-md transition-colors",
                    selected ? "bg-secondary" : "hover:bg-accent/60",
                  )}
                >
                  <button
                    type="button"
                    onClick={() => onToggleRun(run.meta.id)}
                    onDoubleClick={() => onSoloRun(run.meta.id)}
                    title="Click to compare. Double-click to show only this run."
                    aria-pressed={selected}
                    className="flex min-w-0 flex-1 items-start gap-2.5 px-2 py-2 text-left"
                  >
                    <span
                      className="mt-[3px] flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-[4px] border-[1.5px] transition-colors"
                      style={{
                        borderColor: color,
                        backgroundColor: selected ? color : "transparent",
                      }}
                    />
                    <span className="min-w-0 flex-1">
                      <span className="flex items-baseline justify-between gap-2">
                        <span
                          className={cn(
                            "truncate text-[13px] font-medium",
                            selected ? "text-foreground" : "text-foreground/80",
                          )}
                        >
                          {run.meta.name}
                        </span>
                        {metric && (
                          <span
                            className={cn(
                              "shrink-0 font-mono text-[12px] text-muted-foreground tabular-nums",
                              // Touch screens show the delete button all the time, so leave room.
                              canDelete && "group-hover:opacity-0 [@media(hover:none)]:pr-6",
                            )}
                            title={`Best ${metric.label}`}
                          >
                            {metric.value}
                          </span>
                        )}
                      </span>
                      <span className="mt-0.5 flex items-center justify-between gap-2 text-[12px] text-muted-foreground tabular-nums">
                        <span className="truncate">
                          {run.meta.type} · {formatCompact(run.latest?.step, 1)} steps
                        </span>
                        {isRunning ? (
                          <span className="inline-flex shrink-0 items-center gap-1.5 text-foreground">
                            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-good" />
                            Running
                          </span>
                        ) : (
                          <span className="shrink-0">
                            {formatRelativeTime(run.meta.updated_at)}
                          </span>
                        )}
                      </span>
                    </span>
                  </button>

                  {canDelete && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setConfirmDeleteId(run.meta.id);
                      }}
                      title={`Delete ${run.meta.name}`}
                      aria-label={`Delete ${run.meta.name}`}
                      className="absolute top-2 right-1.5 rounded p-1 text-muted-foreground opacity-0 transition-opacity hover:bg-background hover:text-destructive focus:opacity-100 group-hover:opacity-100 [@media(hover:none)]:opacity-100"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden w-[272px] shrink-0 border-r border-border lg:block">
        <div className="sticky top-14 h-[calc(100vh-3.5rem)]">{body}</div>
      </aside>

      {openMobile && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/50 backdrop-blur-xs" onClick={onCloseMobile} />
          <div className="relative z-10 h-full w-[280px] max-w-[84vw] border-r border-border shadow-2xl">
            {body}
          </div>
        </div>
      )}
    </>
  );
}
