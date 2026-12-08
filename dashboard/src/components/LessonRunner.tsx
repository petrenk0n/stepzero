import { AlertTriangle, ArrowUpRight, Check, Copy, Play, Square, Terminal } from "lucide-react";
import { createContext, memo, useContext, useEffect, useMemo, useRef, useState } from "react";
import { MODEL_PRESETS, type ModelPresetId, presetVramWarning } from "@/lib/format";
import type { JobKind, JobRecord, JobsSnapshot } from "@/lib/types";
import { cn, copyText } from "@/lib/utils";

export interface RunnerContextValue {
  snapshot: JobsSnapshot;
  defaultPreset: ModelPresetId;
  gpuMemGb: number | null;
  startJob: (payload: Record<string, unknown>) => Promise<JobRecord>;
  stopJob: (id: string) => Promise<void>;
  openRun: (runId: string) => void;
}

export const RunnerContext = createContext<RunnerContextValue | null>(null);

interface ParsedRunSpec {
  kind: JobKind;
  preset?: ModelPresetId;
  name?: string;
  optim?: "adamw" | "muon";
  steps?: number;
  dataset?: "fineweb-edu" | "tinystories";
  lr?: number;
  schedule?: "wsd" | "cosine";
  qk_norm?: boolean;
  compile?: boolean;
  n_kv_heads?: number | "mha";
  n_experts?: number;
  top_k?: number;
  aux_loss_coef?: number;
  attn_type?: "gqa" | "mla";
  kv_lora_rank?: number;
  updates?: number;
  clip_eps?: number;
  ent_coef?: number;
  gae_lambda?: number;
}

function parseRunBlock(raw: string): ParsedRunSpec | null {
  const map: Record<string, string> = {};
  for (const line of raw.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const idx = trimmed.indexOf(":");
    if (idx === -1) continue;
    const key = trimmed.slice(0, idx).trim().toLowerCase();
    const val = trimmed.slice(idx + 1).trim();
    map[key] = val;
  }
  const kind = map.kind as JobKind | undefined;
  if (
    kind !== "verify_model" &&
    kind !== "bench_gpu" &&
    kind !== "bench_kv_cache" &&
    kind !== "train_m1" &&
    kind !== "train_ppo"
  ) {
    return null;
  }
  const spec: ParsedRunSpec = { kind };
  if (map.preset === "tiny" || map.preset === "small" || map.preset === "medium") {
    spec.preset = map.preset;
  }
  if (map.name) spec.name = map.name;
  if (map.optim === "adamw" || map.optim === "muon") spec.optim = map.optim;
  if (map.steps && Number.isFinite(Number(map.steps))) spec.steps = Number(map.steps);
  if (map.dataset === "fineweb-edu" || map.dataset === "tinystories") spec.dataset = map.dataset;
  if (map.lr && Number.isFinite(Number(map.lr))) spec.lr = Number(map.lr);
  if (map.schedule === "wsd" || map.schedule === "cosine") spec.schedule = map.schedule;
  if (map.qk_norm === "false") spec.qk_norm = false;
  if (map.qk_norm === "true") spec.qk_norm = true;
  if (map.compile === "false") spec.compile = false;
  if (map.compile === "true") spec.compile = true;
  if (map.n_kv_heads === "mha") {
    spec.n_kv_heads = "mha";
  } else if (map.n_kv_heads && Number.isFinite(Number(map.n_kv_heads))) {
    spec.n_kv_heads = Number(map.n_kv_heads);
  }
  if (map.n_experts && Number.isFinite(Number(map.n_experts))) spec.n_experts = Number(map.n_experts);
  if (map.top_k && Number.isFinite(Number(map.top_k))) spec.top_k = Number(map.top_k);
  if (map.aux_loss_coef !== undefined && Number.isFinite(Number(map.aux_loss_coef))) {
    spec.aux_loss_coef = Number(map.aux_loss_coef);
  }
  if (map.attn_type === "gqa" || map.attn_type === "mla") spec.attn_type = map.attn_type;
  if (map.kv_lora_rank && Number.isFinite(Number(map.kv_lora_rank))) {
    spec.kv_lora_rank = Number(map.kv_lora_rank);
  }
  if (map.updates && Number.isFinite(Number(map.updates))) spec.updates = Number(map.updates);
  if (map.clip_eps !== undefined && Number.isFinite(Number(map.clip_eps))) {
    spec.clip_eps = Number(map.clip_eps);
  }
  if (map.ent_coef !== undefined && Number.isFinite(Number(map.ent_coef))) {
    spec.ent_coef = Number(map.ent_coef);
  }
  if (map.gae_lambda !== undefined && Number.isFinite(Number(map.gae_lambda))) {
    spec.gae_lambda = Number(map.gae_lambda);
  }
  return spec;
}

function resolveKvHeads(
  raw: number | "mha" | undefined,
  preset: ModelPresetId,
): number | undefined {
  if (raw === undefined) return undefined;
  if (raw === "mha") {
    return MODEL_PRESETS.find((p) => p.id === preset)?.heads;
  }
  return raw;
}

function buildDisplayCommand(spec: ParsedRunSpec, preset: ModelPresetId): string {
  if (spec.kind === "verify_model") {
    return `PYTHONPATH=. python scripts/verify_model.py --preset ${preset}`;
  }
  if (spec.kind === "bench_kv_cache") {
    return `PYTHONPATH=. python scripts/bench_kv_cache.py --preset ${preset}`;
  }
  if (spec.kind === "bench_gpu") {
    return "PYTHONPATH=. python scripts/bench_gpu.py";
  }
  if (spec.kind === "train_ppo") {
    const parts = [
      "PYTHONPATH=. python scripts/train_ppo.py",
      `--name ${spec.name ?? "m3-ppo-cartpole"}`,
      `--updates ${spec.updates ?? 80}`,
    ];
    if (spec.clip_eps !== undefined) parts.push(`--clip-eps ${spec.clip_eps}`);
    if (spec.ent_coef !== undefined) parts.push(`--ent-coef ${spec.ent_coef}`);
    if (spec.gae_lambda !== undefined) parts.push(`--gae-lambda ${spec.gae_lambda}`);
    if (spec.lr !== undefined) parts.push(`--lr ${spec.lr}`);
    return parts.join(" ");
  }
  const name = spec.name ?? `m1-${preset}-${spec.optim ?? "adamw"}`;
  const parts = [
    "PYTHONPATH=. python scripts/train_m1.py",
    `--preset ${preset}`,
    `--name ${name}`,
    `--optim ${spec.optim ?? "adamw"}`,
    `--steps ${spec.steps ?? 100}`,
  ];
  if (spec.dataset && spec.dataset !== "fineweb-edu") parts.push(`--dataset ${spec.dataset}`);
  if (spec.schedule && spec.schedule !== "wsd") parts.push(`--schedule ${spec.schedule}`);
  if (spec.lr !== undefined) parts.push(`--lr ${spec.lr}`);
  if (spec.qk_norm === false) parts.push("--no-qk-norm");
  if (spec.compile === false) parts.push("--no-compile");
  const kv = resolveKvHeads(spec.n_kv_heads, preset);
  if (kv !== undefined) parts.push(`--n-kv-heads ${kv}`);
  if (spec.n_experts && spec.n_experts > 1) {
    parts.push(`--n-experts ${spec.n_experts}`, `--top-k ${spec.top_k ?? 2}`);
    if (spec.aux_loss_coef !== undefined) parts.push(`--aux-loss-coef ${spec.aux_loss_coef}`);
  }
  if (spec.attn_type === "mla") {
    parts.push("--attn-type mla");
    if (spec.kv_lora_rank !== undefined) parts.push(`--kv-lora-rank ${spec.kv_lora_rank}`);
  }
  return parts.join(" ");
}

const SCRIPT_PATHS: Record<JobKind, string> = {
  verify_model: "scripts/verify_model.py",
  bench_gpu: "scripts/bench_gpu.py",
  bench_kv_cache: "scripts/bench_kv_cache.py",
  train_m1: "scripts/train_m1.py",
  train_ppo: "scripts/train_ppo.py",
};

export const LessonRunner = memo(function LessonRunner({ raw }: { raw: string }) {
  const ctx = useContext(RunnerContext);
  const spec = useMemo(() => parseRunBlock(raw), [raw]);
  const [preset, setPreset] = useState<"tiny" | "small" | "medium">(
    () => spec?.preset ?? ctx?.defaultPreset ?? "small",
  );
  const [userPickedPreset, setUserPickedPreset] = useState(Boolean(spec?.preset));
  const [lastJobId, setLastJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const outputRef = useRef<HTMLPreElement | null>(null);

  useEffect(() => {
    if (!userPickedPreset && ctx?.defaultPreset) {
      setPreset(ctx.defaultPreset);
    }
  }, [ctx?.defaultPreset, userPickedPreset]);

  const job: JobRecord | null = useMemo(() => {
    if (!ctx || !spec) return null;
    if (lastJobId) {
      const found = ctx.snapshot.jobs.find((j) => j.id === lastJobId);
      if (found) return found;
    }
    // Also surface an already-running job of the same kind/name if reloaded mid-run
    const active = ctx.snapshot.jobs.find(
      (j) =>
        j.status === "running" &&
        j.kind === spec.kind &&
        (!spec.name || j.runName === spec.name),
    );
    return active ?? null;
  }, [ctx, lastJobId, spec]);

  useEffect(() => {
    if (outputRef.current) {
      outputRef.current.scrollTop = outputRef.current.scrollHeight;
    }
  }, [job?.output.length]);

  if (!spec) {
    return (
      <pre className="my-4 overflow-x-auto rounded-lg border border-border bg-background/70 p-4 font-mono text-xs text-muted-foreground">
        {raw}
      </pre>
    );
  }

  const command = buildDisplayCommand(spec, preset);
  const readOnly = ctx?.snapshot.readOnly ?? true;
  const activeJobId = ctx?.snapshot.activeJobId ?? null;
  const isThisRunning = job?.status === "running";
  const anotherRunning = Boolean(activeJobId && (!job || activeJobId !== job.id));

  const handleRun = async () => {
    if (!ctx || submitting) return;
    setError(null);
    setSubmitting(true);
    try {
      const payload: Record<string, unknown> = { kind: spec.kind };
      if (spec.kind !== "bench_gpu" && spec.kind !== "train_ppo") payload.preset = preset;
      if (spec.kind === "train_ppo") {
        if (spec.name) payload.name = spec.name;
        if (spec.updates !== undefined) payload.updates = spec.updates;
        if (spec.clip_eps !== undefined) payload.clip_eps = spec.clip_eps;
        if (spec.ent_coef !== undefined) payload.ent_coef = spec.ent_coef;
        if (spec.gae_lambda !== undefined) payload.gae_lambda = spec.gae_lambda;
        if (spec.lr !== undefined) payload.lr = spec.lr;
      }
      if (spec.kind === "train_m1") {
        if (spec.name) payload.name = spec.name;
        if (spec.optim) payload.optim = spec.optim;
        if (spec.steps) payload.steps = spec.steps;
        if (spec.dataset) payload.dataset = spec.dataset;
        if (spec.lr !== undefined) payload.lr = spec.lr;
        if (spec.schedule) payload.schedule = spec.schedule;
        if (spec.qk_norm !== undefined) payload.qk_norm = spec.qk_norm;
        if (spec.compile !== undefined) payload.compile = spec.compile;
        const kv = resolveKvHeads(spec.n_kv_heads, preset);
        if (kv !== undefined) payload.n_kv_heads = kv;
        if (spec.n_experts !== undefined) payload.n_experts = spec.n_experts;
        if (spec.top_k !== undefined) payload.top_k = spec.top_k;
        if (spec.aux_loss_coef !== undefined) payload.aux_loss_coef = spec.aux_loss_coef;
        if (spec.attn_type !== undefined) payload.attn_type = spec.attn_type;
        if (spec.kv_lora_rank !== undefined) payload.kv_lora_rank = spec.kv_lora_rank;
      }
      const created = await ctx.startJob(payload);
      setLastJobId(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleStop = async () => {
    if (!ctx || !job) return;
    await ctx.stopJob(job.id);
  };

  const handleCopy = async () => {
    const ok = await copyText(command);
    if (!ok) return;
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="my-5 overflow-hidden rounded-xl border border-border bg-background">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border/70 bg-muted/35 px-4 py-2.5">
        <div className="flex items-center gap-2 font-mono text-[12px] text-foreground">
          <Terminal className="h-3.5 w-3.5 text-muted-foreground" />
          <span>{SCRIPT_PATHS[spec.kind]}</span>
          <span className="hidden text-muted-foreground sm:inline">· runs on this machine</span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex h-7 items-center gap-1 rounded-md border border-border bg-background px-2.5 font-mono text-[11.5px] text-muted-foreground transition-colors hover:text-foreground"
          >
            {copied ? <Check className="h-3 w-3 text-good" /> : <Copy className="h-3 w-3" />}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>

          {!readOnly &&
            (isThisRunning ? (
              <button
                type="button"
                onClick={handleStop}
                className="inline-flex h-7 items-center gap-1.5 rounded-md border border-destructive/40 bg-destructive/10 px-3 text-[12px] font-medium text-destructive transition-colors hover:bg-destructive/15"
              >
                <Square className="h-3 w-3 fill-current" />
                <span>Stop</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={handleRun}
                disabled={anotherRunning || submitting}
                title={anotherRunning ? "Another job is currently running" : "Execute on this machine"}
                className="inline-flex h-7 items-center gap-1.5 rounded-md bg-foreground px-3 text-[12px] font-medium text-background transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Play className="h-3 w-3 fill-current" />
                <span>{submitting ? "Starting…" : "Run"}</span>
              </button>
            ))}
        </div>
      </div>

      {spec.kind !== "bench_gpu" && spec.kind !== "train_ppo" && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border/60 px-4 py-2 text-[12px]">
          <span className="text-muted-foreground">
            Model preset
            {preset === ctx?.defaultPreset && ctx?.gpuMemGb !== null && (
              <span className="ml-1.5 text-[11.5px] text-muted-foreground/80">
                · recommended for your {Math.round(ctx.gpuMemGb)} GB GPU
              </span>
            )}
          </span>
          <div className="inline-flex items-center rounded-md border border-border bg-card p-0.5">
            {MODEL_PRESETS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                disabled={isThisRunning}
                onClick={() => {
                  setPreset(opt.id);
                  setUserPickedPreset(true);
                }}
                className={cn(
                  "rounded-[4px] px-2.5 py-1 font-mono text-[11.5px] transition-colors disabled:opacity-50",
                  preset === opt.id
                    ? "bg-secondary font-medium text-foreground"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                {opt.id} · {opt.params}
                {spec.kind === "train_m1" ? ` (~${opt.estVramGb}G)` : ""}
              </button>
            ))}
          </div>
        </div>
      )}

      {spec.kind === "train_m1" && presetVramWarning(preset, ctx?.gpuMemGb ?? null) && (
        <div className="flex items-center gap-2 border-b border-warn/30 bg-warn/10 px-4 py-2 text-[12px] text-warn">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
          <span>{presetVramWarning(preset, ctx?.gpuMemGb ?? null)}</span>
        </div>
      )}

      <pre className="overflow-x-auto px-4 py-3 font-mono text-[12px] leading-6 text-foreground/90">
        {command}
      </pre>

      {error && (
        <div className="border-t border-destructive/30 bg-destructive/10 px-4 py-2.5 text-[12.5px] text-destructive">
          {error}
        </div>
      )}

      {job && (
        <div className="border-t border-border bg-card/70">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border/60 px-4 py-2 text-[12px]">
            <span className="inline-flex items-center gap-2 font-mono">
              <span
                className={cn(
                  "h-1.5 w-1.5 rounded-full",
                  job.status === "running" && "animate-pulse bg-good",
                  job.status === "completed" && "bg-good",
                  job.status === "failed" && "bg-destructive",
                  job.status === "stopped" && "bg-muted-foreground",
                )}
              />
              <span className="text-foreground">
                {job.status === "running"
                  ? "Running on local hardware…"
                  : job.status === "completed"
                    ? "Completed"
                    : job.status === "stopped"
                      ? "Stopped"
                      : `Failed (exit ${job.exitCode ?? "?"})`}
              </span>
            </span>

            {job.runId && ctx ? (
              <button
                type="button"
                onClick={() => ctx.openRun(job.runId!)}
                className="inline-flex items-center gap-1.5 rounded-md bg-foreground px-3 py-1 text-[12px] font-medium text-background transition-opacity hover:opacity-90"
              >
                <span>View in dashboard</span>
                <ArrowUpRight className="h-3.5 w-3.5" />
              </button>
            ) : (
              (job.kind === "train_m1" || job.kind === "train_ppo") &&
              job.status === "running" && (
                <span className="font-mono text-[11.5px] text-muted-foreground">
                  Initializing run…
                </span>
              )
            )}
          </div>

          <pre
            ref={outputRef}
            className="max-h-64 overflow-y-auto px-4 py-3 font-mono text-[12px] leading-5 text-muted-foreground"
          >
            {job.output.length > 0 ? job.output.join("\n") : "Waiting for output…"}
          </pre>
        </div>
      )}
    </div>
  );
});
