import { existsSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import type {
  DocEntry,
  GpuStatus,
  JobKind,
  JobRecord,
  JobsSnapshot,
  MetricPoint,
  RunDetail,
  RunMeta,
  RunSummary,
  SampleEntry,
  SourceFileEntry,
} from "./src/lib/types";

const PORT = Number(process.env.PORT ?? 8080);
const HOST = process.env.HOST ?? "127.0.0.1";
const READ_ONLY = process.env.READ_ONLY === "1" || process.env.READ_ONLY === "true";
const REPO_ROOT = path.resolve(import.meta.dir, "..");
const RUNS_DIR = path.resolve(process.env.RUNS_DIR ?? path.join(REPO_ROOT, "runs"));
const DOCS_DIR = path.join(REPO_ROOT, "docs");
const DIST_DIR = path.join(import.meta.dir, "dist");

const RESERVED_KEYS = new Set(["step", "tokens", "wall_time", "ts"]);

function safeReadJson<T>(filePath: string, fallback: T): T {
  try {
    return JSON.parse(readFileSync(filePath, "utf-8")) as T;
  } catch {
    return fallback;
  }
}

function readJsonl<T>(filePath: string): T[] {
  if (!existsSync(filePath)) return [];
  const raw = readFileSync(filePath, "utf-8");
  const out: T[] = [];
  for (const line of raw.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      out.push(JSON.parse(trimmed) as T);
    } catch {
      // Ignore partial line while a training loop is flushing
    }
  }
  return out;
}

function listRunDirs(): string[] {
  if (!existsSync(RUNS_DIR)) return [];
  return readdirSync(RUNS_DIR)
    .filter((name) => {
      const full = path.join(RUNS_DIR, name);
      return statSync(full).isDirectory() && existsSync(path.join(full, "run.json"));
    })
    .sort()
    .reverse();
}

function loadRunDetail(id: string): RunDetail | null {
  const safeId = path.basename(id);
  const dir = path.join(RUNS_DIR, safeId);
  const metaPath = path.join(dir, "run.json");
  if (!existsSync(metaPath)) return null;
  const meta = safeReadJson<RunMeta>(metaPath, {
    id: safeId,
    name: safeId,
    type: "pretrain",
    status: "completed",
    tags: [],
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  });
  const config = safeReadJson<Record<string, unknown>>(path.join(dir, "config.json"), {});
  const metrics = readJsonl<MetricPoint>(path.join(dir, "metrics.jsonl"));
  const samples = readJsonl<SampleEntry>(path.join(dir, "samples.jsonl"));
  const logPath = path.join(dir, "train.log");
  const logs = existsSync(logPath)
    ? readFileSync(logPath, "utf-8").split("\n").filter(Boolean).slice(-500)
    : [];
  const hasModel = existsSync(path.join(dir, "model.pt"));
  // Written next to model.pt by the post-training scripts: the model replies to a message
  // instead of continuing a text.
  const chatMeta = safeReadJson<{ examples?: unknown; tools?: unknown } | null>(
    path.join(dir, "chat.json"),
    null,
  );
  const chat =
    hasModel && chatMeta
      ? {
          tools: chatMeta.tools === true,
          examples: Array.isArray(chatMeta.examples)
            ? chatMeta.examples.filter((e): e is string => typeof e === "string").slice(0, 4)
            : [],
        }
      : undefined;
  return { meta, config, metrics, samples, logs, hasModel, chat };
}

function loadRunSummaries(): RunSummary[] {
  const summaries: RunSummary[] = [];
  for (const id of listRunDirs()) {
    const detail = loadRunDetail(id);
    if (!detail) continue;
    const keys = new Set<string>();
    let bestLoss: number | null = null;
    let bestValLoss: number | null = null;
    let bestReward: number | null = null;
    for (const pt of detail.metrics) {
      for (const [k, v] of Object.entries(pt)) {
        if (!RESERVED_KEYS.has(k) && typeof v === "number") keys.add(k);
      }
      if (typeof pt.loss === "number" && (bestLoss === null || pt.loss < bestLoss)) {
        bestLoss = pt.loss;
      }
      if (typeof pt.val_loss === "number" && (bestValLoss === null || pt.val_loss < bestValLoss)) {
        bestValLoss = pt.val_loss;
      }
      if (typeof pt.reward === "number" && (bestReward === null || pt.reward > bestReward)) {
        bestReward = pt.reward;
      }
    }
    summaries.push({
      meta: detail.meta,
      config: detail.config,
      metricKeys: [...keys],
      numPoints: detail.metrics.length,
      numSamples: detail.samples.length,
      latest: detail.metrics.at(-1) ?? null,
      bestLoss,
      bestValLoss,
      bestReward,
    });
  }
  return summaries.sort((a, b) => b.meta.updated_at.localeCompare(a.meta.updated_at));
}

function extractTitle(content: string, fallback: string): string {
  const match = content.match(/^#\s+(.+)$/m);
  return match ? match[1].trim() : fallback;
}

function loadDocs(): DocEntry[] {
  const entries: DocEntry[] = [];
  if (existsSync(DOCS_DIR)) {
    const files = readdirSync(DOCS_DIR)
      .filter((f) => f.endsWith(".md") && !f.startsWith("."))
      .sort((a, b) => {
        const rank = (name: string) =>
          name.startsWith("lesson-") ? 0 : name === "GLOSSARY.md" ? 1 : 2;
        const diff = rank(a) - rank(b);
        return diff !== 0 ? diff : a.localeCompare(b);
      });
    for (const file of files) {
      const full = path.join(DOCS_DIR, file);
      const content = readFileSync(full, "utf-8");
      const st = statSync(full);
      entries.push({
        id: `docs/${file}`,
        title: extractTitle(content, file.replace(/\.md$/, "")),
        path: `docs/${file}`,
        content,
        updatedAt: st.mtime.toISOString(),
      });
    }
  }
  const notesPath = path.join(REPO_ROOT, "NOTES.md");
  if (existsSync(notesPath)) {
    const content = readFileSync(notesPath, "utf-8");
    const st = statSync(notesPath);
    entries.push({
      id: "NOTES.md",
      title: extractTitle(content, "Lab Notebook"),
      path: "NOTES.md",
      content,
      updatedAt: st.mtime.toISOString(),
    });
  }
  return entries;
}

function runsFingerprint(): string {
  if (!existsSync(RUNS_DIR)) return "";
  return listRunDirs()
    .map((id) => {
      const dir = path.join(RUNS_DIR, id);
      const m = existsSync(path.join(dir, "metrics.jsonl"))
        ? statSync(path.join(dir, "metrics.jsonl")).size
        : 0;
      const s = existsSync(path.join(dir, "samples.jsonl"))
        ? statSync(path.join(dir, "samples.jsonl")).size
        : 0;
      const l = existsSync(path.join(dir, "train.log"))
        ? statSync(path.join(dir, "train.log")).size
        : 0;
      const r = statSync(path.join(dir, "run.json")).mtimeMs;
      return `${id}:${m}:${s}:${l}:${Math.floor(r)}`;
    })
    .join("|");
}

function readSystemRam(): { ramUsedGb: number; ramTotalGb: number } {
  try {
    if (os.platform() === "linux" && existsSync("/proc/meminfo")) {
      const text = readFileSync("/proc/meminfo", "utf-8");
      const totalKb = Number(text.match(/^MemTotal:\s+(\d+)/m)?.[1] ?? 0);
      const availKb = Number(text.match(/^MemAvailable:\s+(\d+)/m)?.[1] ?? 0);
      if (totalKb > 0) {
        return {
          ramUsedGb: Math.round(((totalKb - availKb) / 1024 ** 2) * 10) / 10,
          ramTotalGb: Math.round((totalKb / 1024 ** 2) * 10) / 10,
        };
      }
    }
  } catch {
    // Fallback below
  }
  const total = os.totalmem() / 1024 ** 3;
  const used = (os.totalmem() - os.freemem()) / 1024 ** 3;
  return {
    ramUsedGb: Math.round(used * 10) / 10,
    ramTotalGb: Math.round(total * 10) / 10,
  };
}

async function queryGpu(): Promise<GpuStatus> {
  const host = os.hostname();
  const ram = readSystemRam();
  const base: GpuStatus = {
    host,
    platform: `${os.platform()} ${os.arch()}`,
    available: false,
    name: os.platform() === "darwin" ? "Apple Silicon (Local Preview)" : "No NVIDIA GPU detected",
    utilPct: 0,
    memUsedGb: 0,
    memTotalGb: ram.ramTotalGb,
    ramUsedGb: ram.ramUsedGb,
    ramTotalGb: ram.ramTotalGb,
    tempC: 0,
    powerW: 0,
    powerLimitW: 0,
    clockMhz: 0,
    ts: Date.now(),
  };

  try {
    const proc = Bun.spawn(
      [
        "nvidia-smi",
        "--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.current.graphics",
        "--format=csv,noheader,nounits",
      ],
      { stdout: "pipe", stderr: "ignore" },
    );
    const text = (await new Response(proc.stdout).text()).trim();
    const code = await proc.exited;
    if (code !== 0 || !text) return base;
    const first = text.split("\n")[0];
    const parts = first.split(",").map((s) => s.trim());
    if (parts.length < 9) return base;
    return {
      host,
      platform: `${os.platform()} ${os.arch()}`,
      available: true,
      name: parts[0],
      driver: parts[1],
      utilPct: Number(parts[2]) || 0,
      memUsedGb: Math.round(((Number(parts[3]) || 0) / 1024) * 100) / 100,
      memTotalGb: Math.round(((Number(parts[4]) || 0) / 1024) * 100) / 100,
      ramUsedGb: ram.ramUsedGb,
      ramTotalGb: ram.ramTotalGb,
      tempC: Number(parts[5]) || 0,
      powerW: Math.round(Number(parts[6]) || 0),
      powerLimitW: Math.round(Number(parts[7]) || 0),
      clockMhz: Number(parts[8]) || 0,
      ts: Date.now(),
    };
  } catch {
    return base;
  }
}

const PRESET_HEADS: Record<string, number> = { tiny: 6, small: 12, medium: 16 };
const ALLOWED_OPTIMS = new Set(["adamw", "muon"]);
const ALLOWED_SCHEDULES = new Set(["wsd", "cosine"]);
const ALLOWED_DATASETS = new Set(["fineweb-edu", "tinystories"]);
const ALLOWED_SAFETY_VARIANTS = new Set(["naive", "user-only", "refusal", "boundary"]);
const RUN_NAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;
const MAX_OUTPUT_LINES = 400;
const MAX_JOB_HISTORY = 12;

interface ManagedJob {
  record: JobRecord;
  proc: Bun.Subprocess<"ignore", "pipe", "pipe"> | null;
  stopped: boolean;
  preRunDirs: Set<string>;
}

const jobHistory: ManagedJob[] = [];
const sseEncoder = new TextEncoder();
const sseClients = new Set<(chunk: Uint8Array) => boolean>();
let pollTimer: ReturnType<typeof setInterval> | null = null;
let pollInFlight = false;
let lastGpu: GpuStatus | null = null;
let lastFp = runsFingerprint();
let jobNotifyTimer: ReturnType<typeof setTimeout> | null = null;

function encodeSse(event: string, payload: unknown): Uint8Array {
  return sseEncoder.encode(`event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`);
}

function broadcastSse(event: string, payload: unknown): void {
  if (sseClients.size === 0) return;
  const chunk = encodeSse(event, payload);
  for (const send of sseClients) {
    if (!send(chunk)) sseClients.delete(send);
  }
  if (sseClients.size === 0 && pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

async function getGpuCached(): Promise<GpuStatus> {
  if (lastGpu && Date.now() - lastGpu.ts < 1800) return lastGpu;
  lastGpu = await queryGpu();
  return lastGpu;
}

function isTrackedRunJob(kind: JobKind): boolean {
  return kind !== "verify_model" && kind !== "bench_gpu" && kind !== "bench_kv_cache";
}

function ensurePoller(): void {
  if (pollTimer) return;
  pollTimer = setInterval(async () => {
    if (sseClients.size === 0) {
      if (pollTimer) clearInterval(pollTimer);
      pollTimer = null;
      return;
    }
    if (pollInFlight) return;
    pollInFlight = true;
    try {
      lastGpu = await queryGpu();
      broadcastSse("gpu", lastGpu);
      const fp = runsFingerprint();
      if (fp !== lastFp) {
        lastFp = fp;
        const active = getActiveJob();
        if (active && isTrackedRunJob(active.record.kind) && !active.record.runId) {
          detectJobRunId(active);
          notifyJobSubscribers(true);
        }
        broadcastSse("runs", { fingerprint: fp, ts: Date.now() });
      }
    } finally {
      pollInFlight = false;
    }
  }, 2000);
}

function resolvePython(): string {
  const candidates = [
    process.env.STEPZERO_PYTHON,
    path.join(REPO_ROOT, ".venv", "bin", "python"),
    path.join(REPO_ROOT, ".venv", "Scripts", "python.exe"),
    process.env.VIRTUAL_ENV ? path.join(process.env.VIRTUAL_ENV, "bin", "python") : undefined,
  ];
  for (const c of candidates) {
    if (c && existsSync(c)) return c;
  }
  return os.platform() === "win32" ? "python" : "python3";
}

function getActiveJob(): ManagedJob | null {
  return jobHistory.find((j) => j.record.status === "running") ?? null;
}

function getJobsSnapshot(): JobsSnapshot {
  return {
    readOnly: READ_ONLY,
    activeJobId: getActiveJob()?.record.id ?? null,
    jobs: jobHistory.map((j) => j.record),
  };
}

function notifyJobSubscribers(immediate = false): void {
  const flush = () => {
    jobNotifyTimer = null;
    broadcastSse("jobs", getJobsSnapshot());
  };
  if (immediate) {
    if (jobNotifyTimer) clearTimeout(jobNotifyTimer);
    flush();
    return;
  }
  if (!jobNotifyTimer) jobNotifyTimer = setTimeout(flush, 200);
}

function appendJobLine(job: ManagedJob, line: string): void {
  const cleaned = line.replace(/\r$/, "");
  if (!cleaned) return;
  job.record.output.push(cleaned);
  if (job.record.output.length > MAX_OUTPUT_LINES) {
    job.record.output.splice(0, job.record.output.length - MAX_OUTPUT_LINES);
  }
  if (isTrackedRunJob(job.record.kind) && !job.record.runId) {
    detectJobRunId(job);
  }
  notifyJobSubscribers(false);
}

function detectJobRunId(job: ManagedJob): void {
  const created = listRunDirs().find((dir) => !job.preRunDirs.has(dir));
  if (created) job.record.runId = created;
}

async function pumpStream(stream: ReadableStream<Uint8Array>, job: ManagedJob): Promise<void> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() ?? "";
      for (const line of lines) appendJobLine(job, line);
    }
    if (buf) appendJobLine(job, buf);
  } catch {
    // Stream closed
  }
}

type SimpleKind = "verify_model" | "bench_gpu" | "bench_kv_cache";

const SIMPLE_SCRIPTS: Record<SimpleKind, { script: string; label: string; usesPreset: boolean }> = {
  verify_model: { script: "scripts/verify_model.py", label: "Verify model", usesPreset: true },
  bench_kv_cache: { script: "scripts/bench_kv_cache.py", label: "Benchmark KV cache", usesPreset: true },
  bench_gpu: { script: "scripts/bench_gpu.py", label: "Benchmark GPU", usesPreset: false },
};

const SOURCE_FILES_BY_KIND: Record<JobKind, string[]> = {
  verify_model: ["scripts/verify_model.py", "lab/model.py"],
  bench_gpu: ["scripts/bench_gpu.py"],
  bench_kv_cache: ["scripts/bench_kv_cache.py", "lab/model.py"],
  train_m1: ["scripts/train_m1.py", "lab/model.py", "lab/optim.py"],
  train_ppo: ["scripts/train_ppo.py", "lab/rl.py"],
  train_sft: ["scripts/train_sft.py", "lab/post_train.py"],
  train_dpo: ["scripts/train_dpo.py", "lab/post_train.py"],
  train_grpo: ["scripts/train_grpo.py", "lab/rlvr.py"],
  train_safety: ["scripts/train_safety.py", "lab/safety.py"],
  train_tokenizer: ["scripts/train_tokenizer.py", "lab/tokenizer.py"],
  eval_study: ["scripts/eval_study.py", "lab/evals.py"],
  data_study: ["scripts/data_study.py", "lab/data.py"],
  train_instruct: ["scripts/train_instruct.py", "lab/model.py"],
};

function loadSourcesForKind(kind: string): SourceFileEntry[] | null {
  if (!(kind in SOURCE_FILES_BY_KIND)) return null;
  const relPaths = SOURCE_FILES_BY_KIND[kind as JobKind];
  const files: SourceFileEntry[] = [];
  for (const rel of relPaths) {
    const full = path.join(REPO_ROOT, rel);
    if (!existsSync(full)) continue;
    const content = readFileSync(full, "utf-8");
    files.push({ path: rel, content, lines: content.split("\n").length });
  }
  return files;
}

function requirePreset(raw: unknown, fallback: string): string {
  const preset = typeof raw === "string" ? raw : fallback;
  if (!(preset in PRESET_HEADS)) throw new Error(`Invalid preset: ${preset}`);
  return preset;
}

function buildJobSpec(body: Record<string, unknown>): {
  kind: JobKind;
  argv: string[];
  command: string;
  label: string;
  runName: string | null;
} {
  const kind = body.kind as JobKind;
  if (kind in SIMPLE_SCRIPTS) {
    const info = SIMPLE_SCRIPTS[kind as SimpleKind];
    const preset = info.usesPreset ? requirePreset(body.preset, "small") : null;
    const argv = preset ? [info.script, "--preset", preset] : [info.script];
    return {
      kind,
      argv,
      command: `PYTHONPATH=. python ${argv.join(" ")}`,
      label: preset ? `${info.label} (${preset})` : info.label,
      runName: null,
    };
  }

  if (kind === "train_ppo") {
    const runName = (typeof body.name === "string" ? body.name.trim() : "") || "m3-ppo-cartpole";
    if (!RUN_NAME_RE.test(runName)) {
      throw new Error("Run name must start with a letter/digit and use only letters, digits, ., _, -");
    }
    const updates = Number(body.updates ?? 80);
    if (!Number.isInteger(updates) || updates < 10 || updates > 500) {
      throw new Error("Updates must be an integer between 10 and 500");
    }
    const argv = ["scripts/train_ppo.py", "--name", runName, "--updates", String(updates)];
    if (body.clip_eps !== undefined && body.clip_eps !== null && body.clip_eps !== "") {
      const eps = Number(body.clip_eps);
      if (!Number.isFinite(eps) || eps < 0.01 || eps > 20.0) {
        throw new Error("clip_eps must be between 0.01 and 20.0");
      }
      argv.push("--clip-eps", String(eps));
    }
    if (body.ent_coef !== undefined && body.ent_coef !== null && body.ent_coef !== "") {
      const ent = Number(body.ent_coef);
      if (!Number.isFinite(ent) || ent < 0 || ent > 0.5) {
        throw new Error("ent_coef must be between 0 and 0.5");
      }
      argv.push("--ent-coef", String(ent));
    }
    if (body.gae_lambda !== undefined && body.gae_lambda !== null && body.gae_lambda !== "") {
      const lam = Number(body.gae_lambda);
      if (!Number.isFinite(lam) || lam < 0 || lam > 1.0) {
        throw new Error("gae_lambda must be between 0 and 1.0");
      }
      argv.push("--gae-lambda", String(lam));
    }
    if (body.lr !== undefined && body.lr !== null && body.lr !== "") {
      const lr = Number(body.lr);
      if (!Number.isFinite(lr) || lr < 1e-5 || lr > 0.05) {
        throw new Error("Learning rate must be between 1e-5 and 0.05");
      }
      argv.push("--lr", String(lr));
    }
    return {
      kind,
      argv,
      command: `PYTHONPATH=. python ${argv.join(" ")}`,
      label: `PPO ${runName}`,
      runName,
    };
  }

  if (kind === "train_sft") {
    const runName = (typeof body.name === "string" ? body.name.trim() : "") || "m4-sft-masked";
    if (!RUN_NAME_RE.test(runName)) {
      throw new Error("Run name must start with a letter/digit and use only letters, digits, ., _, -");
    }
    const steps = Number(body.steps ?? 280);
    if (!Number.isInteger(steps) || steps < 10 || steps > 1000) {
      throw new Error("Steps must be an integer between 10 and 1000");
    }
    const argv = ["scripts/train_sft.py", "--name", runName, "--steps", String(steps)];
    if (body.mask_prompt === false) argv.push("--no-mask-prompt");
    if (body.lr !== undefined && body.lr !== null && body.lr !== "") {
      const lr = Number(body.lr);
      if (!Number.isFinite(lr) || lr < 1e-5 || lr > 0.05) {
        throw new Error("Learning rate must be between 1e-5 and 0.05");
      }
      argv.push("--lr", String(lr));
    }
    return {
      kind,
      argv,
      command: `PYTHONPATH=. python ${argv.join(" ")}`,
      label: `SFT ${runName}`,
      runName,
    };
  }

  if (kind === "train_dpo") {
    const runName = (typeof body.name === "string" ? body.name.trim() : "") || "m4-dpo-lora-r8";
    if (!RUN_NAME_RE.test(runName)) {
      throw new Error("Run name must start with a letter/digit and use only letters, digits, ., _, -");
    }
    const steps = Number(body.steps ?? 120);
    if (!Number.isInteger(steps) || steps < 10 || steps > 1000) {
      throw new Error("Steps must be an integer between 10 and 1000");
    }
    const argv = ["scripts/train_dpo.py", "--name", runName, "--steps", String(steps)];
    if (body.lora_rank !== undefined && body.lora_rank !== null && body.lora_rank !== "") {
      const rank = Number(body.lora_rank);
      if (!Number.isInteger(rank) || rank < 0 || rank > 64) {
        throw new Error("lora_rank must be an integer between 0 and 64");
      }
      argv.push("--lora-rank", String(rank));
    }
    if (body.beta !== undefined && body.beta !== null && body.beta !== "") {
      const beta = Number(body.beta);
      if (!Number.isFinite(beta) || beta < 0.001 || beta > 2.0) {
        throw new Error("beta must be between 0.001 and 2.0");
      }
      argv.push("--beta", String(beta));
    }
    if (body.lr !== undefined && body.lr !== null && body.lr !== "") {
      const lr = Number(body.lr);
      if (!Number.isFinite(lr) || lr < 1e-5 || lr > 0.05) {
        throw new Error("Learning rate must be between 1e-5 and 0.05");
      }
      argv.push("--lr", String(lr));
    }
    return {
      kind,
      argv,
      command: `PYTHONPATH=. python ${argv.join(" ")}`,
      label: `DPO ${runName}`,
      runName,
    };
  }

  if (kind === "train_grpo" || kind === "train_safety") {
    const grpo = kind === "train_grpo";
    const variant = typeof body.variant === "string" ? body.variant : "refusal";
    if (!grpo && !ALLOWED_SAFETY_VARIANTS.has(variant)) {
      throw new Error(`Invalid variant: ${variant}`);
    }
    const runName =
      (typeof body.name === "string" ? body.name.trim() : "") ||
      (grpo ? "m4-grpo" : `m4-safety-${variant}`);
    if (!RUN_NAME_RE.test(runName)) {
      throw new Error("Run name must start with a letter/digit and use only letters, digits, ., _, -");
    }
    const argv = [grpo ? "scripts/train_grpo.py" : "scripts/train_safety.py", "--name", runName];
    // Optional numeric flags: [body key, CLI flag, min, max, integer only].
    const numeric: [string, string, number, number, boolean][] = grpo
      ? [
          ["updates", "--updates", 5, 300, true],
          ["group_size", "--group-size", 2, 16, true],
          ["beta", "--beta", 0, 1, false],
          ["lr", "--lr", 1e-5, 0.01, false],
        ]
      : [
          ["steps", "--steps", 50, 2000, true],
          ["base_steps", "--base-steps", 100, 3000, true],
        ];
    for (const [key, flag, min, max, int] of numeric) {
      const raw = body[key];
      if (raw === undefined || raw === null || raw === "") continue;
      const v = Number(raw);
      if (!Number.isFinite(v) || v < min || v > max || (int && !Number.isInteger(v))) {
        throw new Error(`${key} must be ${int ? "an integer " : ""}between ${min} and ${max}`);
      }
      argv.push(flag, String(v));
    }
    if (grpo) {
      const verifier = typeof body.verifier === "string" ? body.verifier : "strict";
      if (verifier !== "strict" && verifier !== "lenient") {
        throw new Error(`Invalid verifier: ${verifier}`);
      }
      if (verifier !== "strict") argv.push("--verifier", verifier);
      if (body.baseline === false) argv.push("--no-baseline");
      const precision = body.sampler_precision ?? "fp32";
      if (precision !== "fp32" && precision !== "bf16") {
        throw new Error(`Invalid sampler_precision: ${precision}`);
      }
      if (precision !== "fp32") argv.push("--sampler-precision", precision);
    } else {
      argv.push("--variant", variant);
    }
    return {
      kind,
      argv,
      command: `PYTHONPATH=. python ${argv.join(" ")}`,
      label: `${grpo ? "GRPO" : "Safety"} ${runName}`,
      runName,
    };
  }

  if (kind === "data_study" || kind === "train_instruct") {
    const data = kind === "data_study";
    const argv = [data ? "scripts/data_study.py" : "scripts/train_instruct.py"];
    const runName = typeof body.name === "string" ? body.name.trim() : "";
    if (runName && !RUN_NAME_RE.test(runName)) {
      throw new Error("Run name must start with a letter/digit and use only letters, digits, ., _, -");
    }
    if (runName) argv.push("--name", runName);
    if (body.steps !== undefined && body.steps !== null && body.steps !== "") {
      const steps = Number(body.steps);
      if (!Number.isInteger(steps) || steps < 50 || steps > 3000) {
        throw new Error("steps must be an integer between 50 and 3000");
      }
      argv.push("--steps", String(steps));
    }
    if (data) {
      const corpus = body.corpus === undefined ? "clean" : body.corpus;
      if (corpus !== "clean" && corpus !== "dirty" && corpus !== "cleaned") {
        throw new Error("corpus must be clean, dirty, or cleaned");
      }
      argv.push("--variant", corpus);
    } else {
      // "latest" picks the newest saved TinyStories run; "scratch" starts from random weights.
      const init = body.init === undefined ? "latest" : body.init;
      if (typeof init !== "string" || !RUN_NAME_RE.test(init)) {
        throw new Error("init must be latest, scratch, or a run id");
      }
      argv.push("--init-from", init);
    }
    return {
      kind,
      argv,
      command: `PYTHONPATH=. python ${argv.join(" ")}`,
      label: `${data ? "Data study" : "Instruction tuning"} ${runName || argv[0]}`,
      runName: runName || (data ? "m6-data" : "m4-instruct"),
    };
  }

  if (kind === "train_tokenizer" || kind === "eval_study") {
    const tokenizer = kind === "train_tokenizer";
    const argv = [tokenizer ? "scripts/train_tokenizer.py" : "scripts/eval_study.py"];
    const runName = typeof body.name === "string" ? body.name.trim() : "";
    if (runName && !RUN_NAME_RE.test(runName)) {
      throw new Error("Run name must start with a letter/digit and use only letters, digits, ., _, -");
    }
    if (runName) argv.push("--name", runName);
    // Optional integer flags: [body key, CLI flag, min, max].
    const numeric: [string, string, number, number][] = tokenizer
      ? [
          ["vocab_size", "--vocab-size", 256, 4096],
          ["steps", "--steps", 50, 3000],
        ]
      : [
          ["steps", "--steps", 50, 3000],
          ["seed", "--seed", 0, 9999],
        ];
    for (const [key, flag, min, max] of numeric) {
      const raw = body[key];
      if (raw === undefined || raw === null || raw === "") continue;
      const v = Number(raw);
      if (!Number.isInteger(v) || v < min || v > max) {
        throw new Error(`${key} must be an integer between ${min} and ${max}`);
      }
      argv.push(flag, String(v));
    }
    if (!tokenizer && body.leak !== undefined && typeof body.leak !== "boolean") {
      throw new Error("leak must be true or false");
    }
    if (!tokenizer && body.leak === true) argv.push("--leak");
    return {
      kind,
      argv,
      command: `PYTHONPATH=. python ${argv.join(" ")}`,
      label: `${tokenizer ? "Tokenizer" : "Eval study"} ${runName || argv[0]}`,
      runName: runName || (tokenizer ? "m1-tok" : "m5-eval"),
    };
  }

  if (kind !== "train_m1") throw new Error("Unknown job kind");

  const preset = requirePreset(body.preset, "tiny");
  const optim = typeof body.optim === "string" ? body.optim : "adamw";
  if (!ALLOWED_OPTIMS.has(optim)) throw new Error(`Invalid optimizer: ${optim}`);

  const steps = Number(body.steps ?? 100);
  if (!Number.isInteger(steps) || steps < 10 || steps > 5000) {
    throw new Error("Steps must be an integer between 10 and 5000");
  }

  const dataset = typeof body.dataset === "string" ? body.dataset : "fineweb-edu";
  if (!ALLOWED_DATASETS.has(dataset)) throw new Error(`Invalid dataset: ${dataset}`);

  const schedule = typeof body.schedule === "string" ? body.schedule : "wsd";
  if (!ALLOWED_SCHEDULES.has(schedule)) throw new Error(`Invalid schedule: ${schedule}`);

  const runName = (typeof body.name === "string" ? body.name.trim() : "") || `m1-${preset}-${optim}`;
  if (!RUN_NAME_RE.test(runName)) {
    throw new Error("Run name must start with a letter/digit and use only letters, digits, ., _, -");
  }

  const argv = [
    "scripts/train_m1.py",
    "--preset",
    preset,
    "--name",
    runName,
    "--optim",
    optim,
    "--steps",
    String(steps),
  ];

  if (dataset !== "fineweb-edu") argv.push("--dataset", dataset);
  if (schedule !== "wsd") argv.push("--schedule", schedule);

  if (body.lr !== undefined && body.lr !== null && body.lr !== "") {
    const lr = Number(body.lr);
    if (!Number.isFinite(lr) || lr < 1e-6 || lr > 1.0) {
      throw new Error("Learning rate must be between 1e-6 and 1.0");
    }
    argv.push("--lr", String(lr));
  }

  if (body.qk_norm === false) argv.push("--no-qk-norm");
  if (body.compile === false) argv.push("--no-compile");

  if (body.n_experts !== undefined && body.n_experts !== null && body.n_experts !== "") {
    const experts = Number(body.n_experts);
    if (!Number.isInteger(experts) || ![1, 4, 8].includes(experts)) {
      throw new Error("n_experts must be 1, 4, or 8");
    }
    if (experts > 1) {
      argv.push("--n-experts", String(experts));
      const topK = Number(body.top_k ?? 2);
      if (!Number.isInteger(topK) || topK < 1 || topK > experts) {
        throw new Error(`top_k must be between 1 and ${experts}`);
      }
      argv.push("--top-k", String(topK));
      if (body.aux_loss_coef !== undefined && body.aux_loss_coef !== null && body.aux_loss_coef !== "") {
        const coef = Number(body.aux_loss_coef);
        if (!Number.isFinite(coef) || coef < 0 || coef > 1.0) {
          throw new Error("aux_loss_coef must be between 0 and 1.0");
        }
        argv.push("--aux-loss-coef", String(coef));
      }
    }
  }

  if (body.attn_type === "mla") {
    argv.push("--attn-type", "mla");
    if (body.kv_lora_rank !== undefined && body.kv_lora_rank !== null && body.kv_lora_rank !== "") {
      const rank = Number(body.kv_lora_rank);
      if (!Number.isInteger(rank) || rank < 32 || rank > 512) {
        throw new Error("kv_lora_rank must be an integer between 32 and 512");
      }
      argv.push("--kv-lora-rank", String(rank));
    }
  } else if (body.attn_type !== undefined && body.attn_type !== "gqa") {
    throw new Error(`Invalid attn_type: ${String(body.attn_type)}`);
  }

  if (body.n_kv_heads !== undefined && body.n_kv_heads !== null && body.n_kv_heads !== "") {
    const kv = Number(body.n_kv_heads);
    const heads = PRESET_HEADS[preset];
    if (!Number.isInteger(kv) || kv < 1 || kv > heads || heads % kv !== 0) {
      throw new Error(`n_kv_heads must evenly divide ${heads} for preset ${preset}`);
    }
    argv.push("--n-kv-heads", String(kv));
  }

  const given = (v: unknown) => v !== undefined && v !== null && v !== "";
  if (given(body.local_window)) {
    const window = Number(body.local_window);
    if (!Number.isInteger(window) || window < 0 || window > 1024) {
      throw new Error("local_window must be an integer between 0 and 1024");
    }
    if (window > 0) {
      if (body.attn_type === "mla") throw new Error("local_window needs attn_type gqa");
      argv.push("--local-window", String(window));
      if (given(body.global_every)) {
        const every = Number(body.global_every);
        if (!Number.isInteger(every) || every < 1 || every > 64) {
          throw new Error("global_every must be an integer between 1 and 64");
        }
        argv.push("--global-every", String(every));
      }
    }
  }
  if (given(body.n_loops)) {
    const loops = Number(body.n_loops);
    if (!Number.isInteger(loops) || loops < 1 || loops > 4) {
      throw new Error("n_loops must be an integer between 1 and 4");
    }
    if (loops > 1) argv.push("--n-loops", String(loops));
  }
  if (given(body.n_streams)) {
    const streams = Number(body.n_streams);
    if (!Number.isInteger(streams) || streams < 1 || streams > 4) {
      throw new Error("n_streams must be an integer between 1 and 4");
    }
    if (streams > 1) argv.push("--n-streams", String(streams));
  }

  return {
    kind,
    argv,
    command: `PYTHONPATH=. python ${argv.join(" ")}`,
    label: `Train ${runName}`,
    runName,
  };
}

function startJob(body: Record<string, unknown>): JobRecord {
  if (getActiveJob()) {
    throw Object.assign(new Error("Another job is already running. Stop it first."), { status: 409 });
  }
  const spec = buildJobSpec(body);
  const id = `job-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
  const preRunDirs = new Set(listRunDirs());

  const record: JobRecord = {
    id,
    kind: spec.kind,
    label: spec.label,
    command: spec.command,
    status: "running",
    exitCode: null,
    startedAt: new Date().toISOString(),
    endedAt: null,
    runId: null,
    runName: spec.runName,
    output: [],
  };

  const proc = Bun.spawn([resolvePython(), ...spec.argv], {
    cwd: REPO_ROOT,
    env: { ...process.env, PYTHONPATH: REPO_ROOT, PYTHONUNBUFFERED: "1" },
    stdout: "pipe",
    stderr: "pipe",
  });

  const managed: ManagedJob = { record, proc, stopped: false, preRunDirs };
  jobHistory.unshift(managed);
  if (jobHistory.length > MAX_JOB_HISTORY) jobHistory.pop();
  notifyJobSubscribers(true);

  Promise.all([pumpStream(proc.stdout, managed), pumpStream(proc.stderr, managed)])
    .then(() => proc.exited)
    .then((code) => {
      if (isTrackedRunJob(managed.record.kind) && !managed.record.runId) detectJobRunId(managed);
      managed.proc = null;
      managed.record.exitCode = code;
      managed.record.endedAt = new Date().toISOString();
      managed.record.status = managed.stopped ? "stopped" : code === 0 ? "completed" : "failed";
      notifyJobSubscribers(true);
    })
    .catch((err) => {
      managed.proc = null;
      managed.record.endedAt = new Date().toISOString();
      managed.record.status = "failed";
      appendJobLine(managed, String(err));
      notifyJobSubscribers(true);
    });

  return record;
}

function stopJob(id: string): JobRecord | null {
  const managed = jobHistory.find((j) => j.record.id === id);
  if (!managed) return null;
  if (managed.proc && managed.record.status === "running") {
    managed.stopped = true;
    const p = managed.proc;
    try {
      p.kill("SIGTERM");
    } catch {}
    setTimeout(() => {
      if (managed.proc === p && managed.record.status === "running") {
        try {
          p.kill("SIGKILL");
        } catch {}
      }
    }, 4000);
  }
  return managed.record;
}

const ALLOWED_HOSTS = new Set<string>(["localhost", "127.0.0.1", "::1"]);
if (HOST && HOST !== "0.0.0.0" && HOST !== "::") {
  ALLOWED_HOSTS.add(HOST.toLowerCase());
}

function extractHostname(hostHeader: string): string {
  const trimmed = hostHeader.trim().toLowerCase();
  if (trimmed.startsWith("[")) {
    const end = trimmed.indexOf("]");
    return end > 1 ? trimmed.slice(1, end) : "";
  }
  const colon = trimmed.indexOf(":");
  return colon === -1 ? trimmed : trimmed.slice(0, colon);
}

function isAllowedHost(req: Request): boolean {
  const host = req.headers.get("host");
  if (!host) return false;
  return ALLOWED_HOSTS.has(extractHostname(host));
}

function isAllowedMutation(req: Request, url: URL): boolean {
  const fetchSite = req.headers.get("sec-fetch-site");
  if (fetchSite && fetchSite !== "same-origin" && fetchSite !== "none") {
    return false;
  }
  const origin = req.headers.get("origin");
  if (origin) {
    try {
      const originHost = new URL(origin).host;
      const reqHost = req.headers.get("host") ?? url.host;
      if (originHost !== reqHost) return false;
    } catch {
      return false;
    }
  }
  return true;
}

class HttpError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

let generating = false;

// Runs scripts/generate.py against a run's saved model.pt. One request at a time, and never
// while a training job holds the GPU.
async function generateFromRun(body: Record<string, unknown>): Promise<unknown> {
  const runId = typeof body.runId === "string" ? body.runId : "";
  if (!runId || path.basename(runId) !== runId || runId === "." || runId === "..") {
    throw new HttpError(400, "Invalid run id");
  }
  const runDir = path.resolve(RUNS_DIR, runId);
  if (!existsSync(path.join(runDir, "model.pt"))) {
    throw new HttpError(404, "This run has no saved model");
  }
  const prompt = typeof body.prompt === "string" ? body.prompt : "";
  if (!prompt.trim() || prompt.length > 2000) {
    throw new HttpError(400, "Prompt must be 1-2000 characters");
  }
  const num = (key: string, fallback: number, min: number, max: number): number => {
    const v = body[key] === undefined ? fallback : Number(body[key]);
    if (!Number.isFinite(v) || v < min || v > max) {
      throw new HttpError(400, `${key} must be between ${min} and ${max}`);
    }
    return v;
  };
  const maxNewTokens = Math.round(num("maxNewTokens", 120, 1, 400));
  const temperature = num("temperature", 0.8, 0, 2);
  const topP = num("topP", 0.9, 0.05, 1);
  if (getActiveJob()) throw new HttpError(409, "Wait for the running job to finish first");
  if (generating) throw new HttpError(409, "Another generation is still running");

  generating = true;
  try {
    const proc = Bun.spawn(
      [
        resolvePython(),
        "scripts/generate.py",
        "--json",
        `--run=${runDir}`,
        `--prompt=${prompt}`,
        `--max-new-tokens=${maxNewTokens}`,
        `--temperature=${temperature}`,
        `--top-p=${topP}`,
      ],
      {
        cwd: REPO_ROOT,
        env: { ...process.env, PYTHONPATH: REPO_ROOT, PYTHONUNBUFFERED: "1" },
        stdout: "pipe",
        stderr: "pipe",
      },
    );
    const timer = setTimeout(() => proc.kill(), 120_000);
    const [out, err, code] = await Promise.all([
      new Response(proc.stdout).text(),
      new Response(proc.stderr).text(),
      proc.exited,
    ]);
    clearTimeout(timer);
    const last = out.trim().split("\n").at(-1) ?? "";
    if (code !== 0 || !last.startsWith("{")) {
      throw new HttpError(500, err.trim().split("\n").at(-1) || "Generation failed");
    }
    return JSON.parse(last);
  } finally {
    generating = false;
  }
}

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

Bun.serve({
  hostname: HOST,
  port: PORT,
  idleTimeout: 120,
  async fetch(req) {
    if (!isAllowedHost(req)) {
      return json({ error: "Invalid Host header" }, 403);
    }
    const url = new URL(req.url);
    if (req.method === "OPTIONS") return new Response(null, { status: 403 });
    if ((req.method === "POST" || req.method === "DELETE") && !isAllowedMutation(req, url)) {
      return json({ error: "Cross-origin requests are not allowed" }, 403);
    }

    if (url.pathname === "/api/runs") {
      if (req.method !== "GET") return json({ error: "Method not allowed" }, 405);
      return json({ runs: loadRunSummaries(), runsDir: RUNS_DIR });
    }

    if (url.pathname.startsWith("/api/runs/")) {
      const id = decodeURIComponent(url.pathname.slice("/api/runs/".length));
      if (req.method === "DELETE") {
        if (READ_ONLY) return json({ error: "Dashboard is running in read-only mode" }, 403);
        const safeId = path.basename(id);
        if (!safeId || safeId !== id || safeId === "." || safeId === "..") {
          return json({ error: "Invalid run id" }, 400);
        }
        const active = getActiveJob();
        if (active && active.record.runId === safeId) {
          return json({ error: "Stop the active job before deleting this run" }, 409);
        }
        const target = path.resolve(RUNS_DIR, safeId);
        if (!target.startsWith(`${RUNS_DIR}${path.sep}`) || !existsSync(path.join(target, "run.json"))) {
          return json({ error: "Run not found" }, 404);
        }
        rmSync(target, { recursive: true, force: true });
        return json({ deleted: safeId, runs: loadRunSummaries() });
      }
      const detail = loadRunDetail(id);
      if (!detail) return json({ error: "Run not found" }, 404);
      return json(detail);
    }

    if (url.pathname === "/api/gpu") {
      return json(await getGpuCached());
    }

    if (url.pathname === "/api/docs") {
      return json({ docs: loadDocs() });
    }

    if (url.pathname === "/api/source" && req.method === "GET") {
      const kind = url.searchParams.get("kind") ?? "";
      const files = loadSourcesForKind(kind);
      if (!files) return json({ error: "Unknown script kind" }, 404);
      return json({ files });
    }

    if (url.pathname === "/api/generate") {
      if (req.method !== "POST") return json({ error: "Method not allowed" }, 405);
      if (READ_ONLY) return json({ error: "Dashboard is running in read-only mode" }, 403);
      const ct = req.headers.get("content-type") ?? "";
      if (!ct.toLowerCase().includes("application/json")) {
        return json({ error: "Content-Type must be application/json" }, 415);
      }
      try {
        return json(await generateFromRun((await req.json()) as Record<string, unknown>));
      } catch (err) {
        const status = err instanceof HttpError ? err.status : 400;
        return json({ error: err instanceof Error ? err.message : String(err) }, status);
      }
    }

    if (url.pathname === "/api/jobs" && req.method === "GET") {
      return json(getJobsSnapshot());
    }

    if (url.pathname === "/api/jobs" && req.method === "POST") {
      if (READ_ONLY) return json({ error: "Dashboard is running in read-only mode" }, 403);
      const ct = req.headers.get("content-type") ?? "";
      if (!ct.toLowerCase().includes("application/json")) {
        return json({ error: "Content-Type must be application/json" }, 415);
      }
      try {
        const body = (await req.json()) as Record<string, unknown>;
        const job = startJob(body);
        return json({ job, snapshot: getJobsSnapshot() }, 201);
      } catch (err) {
        const status =
          typeof (err as { status?: number })?.status === "number"
            ? (err as { status: number }).status
            : 400;
        const message = err instanceof Error ? err.message : String(err);
        return json({ error: message }, status);
      }
    }

    if (
      url.pathname.startsWith("/api/jobs/") &&
      url.pathname.endsWith("/stop") &&
      req.method === "POST"
    ) {
      if (READ_ONLY) return json({ error: "Dashboard is running in read-only mode" }, 403);
      const id = decodeURIComponent(
        url.pathname.slice("/api/jobs/".length, -"/stop".length),
      );
      const job = stopJob(id);
      if (!job) return json({ error: "Job not found" }, 404);
      return json({ job, snapshot: getJobsSnapshot() });
    }

    if (url.pathname === "/api/stream") {
      let clientSend: ((chunk: Uint8Array) => boolean) | null = null;
      const cleanup = () => {
        if (clientSend) sseClients.delete(clientSend);
        clientSend = null;
        if (sseClients.size === 0 && pollTimer) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
      };

      const stream = new ReadableStream({
        async start(controller) {
          clientSend = (chunk: Uint8Array) => {
            try {
              controller.enqueue(chunk);
              return true;
            } catch {
              return false;
            }
          };
          req.signal.addEventListener("abort", cleanup, { once: true });
          sseClients.add(clientSend);
          ensurePoller();
          if (
            !clientSend(encodeSse("gpu", await getGpuCached())) ||
            !clientSend(encodeSse("jobs", getJobsSnapshot()))
          ) {
            cleanup();
          }
        },
        cancel: cleanup,
      });

      return new Response(stream, {
        headers: {
          "Content-Type": "text/event-stream",
          "Cache-Control": "no-cache",
          Connection: "keep-alive",
        },
      });
    }

    if (url.pathname.startsWith("/api/")) {
      return json({ error: "Not found" }, 404);
    }

    // Serve built SPA in production (GET/HEAD only)
    if (req.method !== "GET" && req.method !== "HEAD") {
      return json({ error: "Method not allowed" }, 405);
    }
    if (existsSync(DIST_DIR)) {
      const reqPath = url.pathname === "/" ? "/index.html" : url.pathname;
      const filePath = path.join(DIST_DIR, path.normalize(reqPath));
      if (filePath.startsWith(DIST_DIR) && existsSync(filePath) && statSync(filePath).isFile()) {
        return new Response(Bun.file(filePath));
      }
      const indexFile = path.join(DIST_DIR, "index.html");
      if (existsSync(indexFile)) return new Response(Bun.file(indexFile));
    }

    return new Response("StepZero API running. Start Vite dev server or run `bun run build`.", {
      status: 200,
    });
  },
});

console.log(`StepZero server listening on http://${HOST}:${PORT} (runs: ${RUNS_DIR})`);
