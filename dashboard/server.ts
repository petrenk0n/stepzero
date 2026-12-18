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
import { macUsedBytes } from "./src/lib/hostMemory";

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

function runsFingerprint(): string {
  return listRunDirs()
    .map((id) => {
      const size = (file: string) => {
        const full = path.join(RUNS_DIR, id, file);
        return existsSync(full) ? statSync(full).size : 0;
      };
      const r = statSync(path.join(RUNS_DIR, id, "run.json")).mtimeMs;
      const sizes = `${size("metrics.jsonl")}:${size("samples.jsonl")}:${size("train.log")}`;
      return `${id}:${sizes}:${Math.floor(r)}`;
    })
    .join("|");
}

async function runText(argv: string[]): Promise<string | null> {
  try {
    const proc = Bun.spawn(argv, { stdout: "pipe", stderr: "ignore" });
    const text = (await new Response(proc.stdout).text()).trim();
    return (await proc.exited) === 0 && text ? text : null;
  } catch {
    return null;
  }
}

// The chip never changes while the server runs, so ask once.
let macChipName: Promise<string> | null = null;
function getMacChipName(): Promise<string> {
  macChipName ??= runText(["sysctl", "-n", "machdep.cpu.brand_string"]).then(
    (name) => name ?? "Apple Silicon",
  );
  return macChipName;
}

async function queryGpu(): Promise<GpuStatus> {
  // Linux counts page cache as used in os.freemem(), so read MemAvailable there instead.
  let totalKb = os.totalmem() / 1024;
  let availKb = os.freemem() / 1024;
  if (os.platform() === "linux") {
    const text = readFileSync("/proc/meminfo", "utf-8");
    totalKb = Number(text.match(/^MemTotal:\s+(\d+)/m)![1]);
    availKb = Number(text.match(/^MemAvailable:\s+(\d+)/m)![1]);
  } else if (os.platform() === "darwin") {
    // os.freemem() counts file cache as used on macOS too, so use Activity Monitor's definition.
    const vmStat = await runText(["vm_stat"]);
    const used = vmStat ? macUsedBytes(vmStat, os.totalmem()) : null;
    if (used !== null) availKb = totalKb - used / 1024;
  }
  const ramTotalGb = Math.round((totalKb / 1024 ** 2) * 10) / 10;
  const base: GpuStatus = {
    host: os.hostname(),
    platform: `${os.platform()} ${os.arch()}`,
    available: false,
    name: os.platform() === "darwin" ? await getMacChipName() : "No NVIDIA GPU detected",
    utilPct: 0,
    memUsedGb: 0,
    memTotalGb: ramTotalGb,
    ramUsedGb: Math.round(((totalKb - availKb) / 1024 ** 2) * 10) / 10,
    ramTotalGb,
    tempC: 0,
    powerW: 0,
    powerLimitW: 0,
    clockMhz: 0,
    ts: Date.now(),
  };

  try {
    const fields =
      "name,driver_version,utilization.gpu,memory.used,memory.total,temperature.gpu," +
      "power.draw,power.limit,clocks.current.graphics";
    const proc = Bun.spawn(
      ["nvidia-smi", `--query-gpu=${fields}`, "--format=csv,noheader,nounits"],
      { stdout: "pipe", stderr: "ignore" },
    );
    const text = (await new Response(proc.stdout).text()).trim();
    const code = await proc.exited;
    if (code !== 0 || !text) return base;
    const parts = text
      .split("\n")[0]
      .split(",")
      .map((s) => s.trim());
    if (parts.length < 9) return base;
    return {
      ...base,
      available: true,
      name: parts[0],
      driver: parts[1],
      utilPct: Number(parts[2]) || 0,
      memUsedGb: Math.round(((Number(parts[3]) || 0) / 1024) * 100) / 100,
      memTotalGb: Math.round(((Number(parts[4]) || 0) / 1024) * 100) / 100,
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

// Every two seconds while a browser is connected: GPU status, and a "runs" event when a run
// directory changed on disk.
async function poll(): Promise<void> {
  if (pollInFlight) return;
  pollInFlight = true;
  try {
    lastGpu = await queryGpu();
    broadcastSse("gpu", lastGpu);
    const fp = runsFingerprint();
    if (fp === lastFp) return;
    lastFp = fp;
    const active = getActiveJob();
    if (active && isTrackedRunJob(active.record.kind) && !active.record.runId) {
      detectJobRunId(active);
      notifyJobSubscribers(true);
    }
    broadcastSse("runs", { fingerprint: fp, ts: Date.now() });
  } finally {
    pollInFlight = false;
  }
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

const SIMPLE_SCRIPTS: Record<SimpleKind, { label: string; usesPreset: boolean }> = {
  verify_model: { label: "Verify model", usesPreset: true },
  bench_kv_cache: { label: "Benchmark KV cache", usesPreset: true },
  bench_gpu: { label: "Benchmark GPU", usesPreset: false },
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

function requirePreset(raw: unknown, fallback: string): string {
  const preset = typeof raw === "string" ? raw : fallback;
  if (!(preset in PRESET_HEADS)) throw new Error(`Invalid preset: ${preset}`);
  return preset;
}

// Validates the request into an argv for one of the repo's scripts, then starts it. Every value
// that reaches the command line is a checked number, a name matching RUN_NAME_RE, or a constant.
function startJob(body: Record<string, unknown>): JobRecord {
  if (getActiveJob()) throw new HttpError(409, "Another job is already running. Stop it first.");
  const kind = body.kind as JobKind;
  let argv: string[] = [];
  let label: string;
  let runName: string | null = null;
  const given = (v: unknown) => v !== undefined && v !== null && v !== "";
  const checked = (raw: unknown, min: number, max: number, int: boolean, error: string) => {
    const v = Number(raw);
    if (!Number.isFinite(v) || v < min || v > max || (int && !Number.isInteger(v))) {
      throw new Error(error);
    }
    return v;
  };
  // An optional numeric flag: skipped when absent, otherwise checked and appended to argv.
  const flag = (key: string, name: string, min: number, max: number, int = false, error = "") => {
    if (!given(body[key])) return;
    const range = `${key} must be ${int ? "an integer " : ""}between ${min} and ${max}`;
    argv.push(name, String(checked(body[key], min, max, int, error || range)));
  };
  const named = (fallback: string) => {
    const name = (typeof body.name === "string" ? body.name.trim() : "") || fallback;
    if (name && !RUN_NAME_RE.test(name)) {
      throw new Error(
        "Run name must start with a letter/digit and use only letters, digits, ., _, -",
      );
    }
    return name;
  };
  const lrError = "Learning rate must be between 1e-5 and 0.05";

  if (Object.hasOwn(SIMPLE_SCRIPTS, kind)) {
    const info = SIMPLE_SCRIPTS[kind as SimpleKind];
    const preset = info.usesPreset ? requirePreset(body.preset, "small") : null;
    argv = preset ? [`scripts/${kind}.py`, "--preset", preset] : [`scripts/${kind}.py`];
    label = preset ? `${info.label} (${preset})` : info.label;
  } else if (kind === "train_ppo") {
    runName = named("m3-ppo-cartpole");
    const error = "Updates must be an integer between 10 and 500";
    const updates = checked(body.updates ?? 80, 10, 500, true, error);
    argv = ["scripts/train_ppo.py", "--name", runName, "--updates", String(updates)];
    flag("clip_eps", "--clip-eps", 0.01, 20, false, "clip_eps must be between 0.01 and 20.0");
    flag("ent_coef", "--ent-coef", 0, 0.5);
    flag("gae_lambda", "--gae-lambda", 0, 1, false, "gae_lambda must be between 0 and 1.0");
    flag("lr", "--lr", 1e-5, 0.05, false, lrError);
    label = `PPO ${runName}`;
  } else if (kind === "train_sft" || kind === "train_dpo") {
    const sft = kind === "train_sft";
    runName = named(sft ? "m4-sft-masked" : "m4-dpo-lora-r8");
    const error = "Steps must be an integer between 10 and 1000";
    const steps = checked(body.steps ?? (sft ? 280 : 120), 10, 1000, true, error);
    argv = [`scripts/${kind}.py`, "--name", runName, "--steps", String(steps)];
    if (sft && body.mask_prompt === false) argv.push("--no-mask-prompt");
    if (!sft) {
      flag("lora_rank", "--lora-rank", 0, 64, true);
      flag("beta", "--beta", 0.001, 2, false, "beta must be between 0.001 and 2.0");
    }
    flag("lr", "--lr", 1e-5, 0.05, false, lrError);
    label = `${sft ? "SFT" : "DPO"} ${runName}`;
  } else if (kind === "train_grpo" || kind === "train_safety") {
    const grpo = kind === "train_grpo";
    const variant = typeof body.variant === "string" ? body.variant : "refusal";
    if (!grpo && !ALLOWED_SAFETY_VARIANTS.has(variant)) {
      throw new Error(`Invalid variant: ${variant}`);
    }
    runName = named(grpo ? "m4-grpo" : `m4-safety-${variant}`);
    argv = [`scripts/${kind}.py`, "--name", runName];
    if (grpo) {
      flag("updates", "--updates", 5, 300, true);
      flag("group_size", "--group-size", 2, 16, true);
      flag("beta", "--beta", 0, 1);
      flag("lr", "--lr", 1e-5, 0.01);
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
      flag("steps", "--steps", 50, 2000, true);
      flag("base_steps", "--base-steps", 100, 3000, true);
      argv.push("--variant", variant);
    }
    label = `${grpo ? "GRPO" : "Safety"} ${runName}`;
  } else if (kind === "data_study" || kind === "train_instruct") {
    const data = kind === "data_study";
    const name = named("");
    argv = name ? [`scripts/${kind}.py`, "--name", name] : [`scripts/${kind}.py`];
    flag("steps", "--steps", 50, 3000, true);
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
    label = `${data ? "Data study" : "Instruction tuning"} ${name || argv[0]}`;
    runName = name || (data ? "m6-data" : "m4-instruct");
  } else if (kind === "train_tokenizer" || kind === "eval_study") {
    const tokenizer = kind === "train_tokenizer";
    const name = named("");
    argv = name ? [`scripts/${kind}.py`, "--name", name] : [`scripts/${kind}.py`];
    if (tokenizer) flag("vocab_size", "--vocab-size", 256, 4096, true);
    flag("steps", "--steps", 50, 3000, true);
    if (!tokenizer) flag("seed", "--seed", 0, 9999, true);
    if (!tokenizer && body.leak !== undefined && typeof body.leak !== "boolean") {
      throw new Error("leak must be true or false");
    }
    if (!tokenizer && body.leak === true) argv.push("--leak");
    label = `${tokenizer ? "Tokenizer" : "Eval study"} ${name || argv[0]}`;
    runName = name || (tokenizer ? "m1-tok" : "m5-eval");
  } else if (kind === "train_m1") {
    const preset = requirePreset(body.preset, "tiny");
    const optim = typeof body.optim === "string" ? body.optim : "adamw";
    if (!ALLOWED_OPTIMS.has(optim)) throw new Error(`Invalid optimizer: ${optim}`);
    const error = "Steps must be an integer between 10 and 5000";
    const steps = checked(body.steps ?? 100, 10, 5000, true, error);
    const dataset = typeof body.dataset === "string" ? body.dataset : "fineweb-edu";
    if (!ALLOWED_DATASETS.has(dataset)) throw new Error(`Invalid dataset: ${dataset}`);
    const schedule = typeof body.schedule === "string" ? body.schedule : "wsd";
    if (!ALLOWED_SCHEDULES.has(schedule)) throw new Error(`Invalid schedule: ${schedule}`);
    runName = named(`m1-${preset}-${optim}`);
    argv = ["scripts/train_m1.py", "--preset", preset, "--name", runName, "--optim", optim];
    argv.push("--steps", String(steps));
    if (dataset !== "fineweb-edu") argv.push("--dataset", dataset);
    if (schedule !== "wsd") argv.push("--schedule", schedule);
    flag("lr", "--lr", 1e-6, 1, false, "Learning rate must be between 1e-6 and 1.0");
    if (body.qk_norm === false) argv.push("--no-qk-norm");
    if (body.compile === false) argv.push("--no-compile");

    const experts = given(body.n_experts) ? Number(body.n_experts) : 1;
    if (![1, 4, 8].includes(experts)) throw new Error("n_experts must be 1, 4, or 8");
    if (experts > 1) {
      argv.push("--n-experts", String(experts));
      const topK = `top_k must be between 1 and ${experts}`;
      argv.push("--top-k", String(checked(body.top_k ?? 2, 1, experts, true, topK)));
      const aux = "aux_loss_coef must be between 0 and 1.0";
      flag("aux_loss_coef", "--aux-loss-coef", 0, 1, false, aux);
    }

    if (body.attn_type === "mla") {
      argv.push("--attn-type", "mla");
      flag("kv_lora_rank", "--kv-lora-rank", 32, 512, true);
    } else if (body.attn_type !== undefined && body.attn_type !== "gqa") {
      throw new Error(`Invalid attn_type: ${String(body.attn_type)}`);
    }

    if (given(body.n_kv_heads)) {
      const kv = Number(body.n_kv_heads);
      const heads = PRESET_HEADS[preset];
      if (!Number.isInteger(kv) || kv < 1 || kv > heads || heads % kv !== 0) {
        throw new Error(`n_kv_heads must evenly divide ${heads} for preset ${preset}`);
      }
      argv.push("--n-kv-heads", String(kv));
    }

    // These three are no-ops at their defaults, so the flag is passed only above them.
    const int = (key: string, min: number, max: number) => {
      const error = `${key} must be an integer between ${min} and ${max}`;
      return given(body[key]) ? checked(body[key], min, max, true, error) : min;
    };
    const window = int("local_window", 0, 1024);
    if (window > 0) {
      if (body.attn_type === "mla") throw new Error("local_window needs attn_type gqa");
      argv.push("--local-window", String(window));
      flag("global_every", "--global-every", 1, 64, true);
    }
    const loops = int("n_loops", 1, 4);
    if (loops > 1) argv.push("--n-loops", String(loops));
    const streams = int("n_streams", 1, 4);
    if (streams > 1) argv.push("--n-streams", String(streams));
    label = `Train ${runName}`;
  } else {
    throw new Error("Unknown job kind");
  }

  const id = `job-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
  const preRunDirs = new Set(listRunDirs());

  const record: JobRecord = {
    id,
    kind,
    label,
    command: `PYTHONPATH=. python ${argv.join(" ")}`,
    status: "running",
    exitCode: null,
    startedAt: new Date().toISOString(),
    endedAt: null,
    runId: null,
    runName,
    output: [],
  };

  const proc = Bun.spawn([resolvePython(), ...argv], {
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
    // The Host header's name without its port; an IPv6 literal comes in brackets.
    const host = (req.headers.get("host") ?? "").trim().toLowerCase();
    const hostname = host.startsWith("[")
      ? (host.match(/^\[([^\]]+)\](:\d+)?$/)?.[1] ?? "")
      : host.split(":")[0];
    if (!ALLOWED_HOSTS.has(hostname)) return json({ error: "Invalid Host header" }, 403);
    const url = new URL(req.url);
    if (req.method === "OPTIONS") return new Response(null, { status: 403 });
    if (req.method === "POST" || req.method === "DELETE") {
      // A browser sends these two headers; a mutation from another site is refused.
      const fetchSite = req.headers.get("sec-fetch-site") || "none";
      const origin = req.headers.get("origin");
      const sameOrigin = !origin || URL.parse(origin)?.host === req.headers.get("host");
      if ((fetchSite !== "same-origin" && fetchSite !== "none") || !sameOrigin) {
        return json({ error: "Cross-origin requests are not allowed" }, 403);
      }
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
        const inside = target.startsWith(`${RUNS_DIR}${path.sep}`);
        if (!inside || !existsSync(path.join(target, "run.json"))) {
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
      const rank = (name: string) =>
        name.startsWith("lesson-") ? 0 : name === "GLOSSARY.md" ? 1 : 2;
      const files = readdirSync(DOCS_DIR)
        .filter((f) => f.endsWith(".md") && !f.startsWith("."))
        .sort((a, b) => rank(a) - rank(b) || a.localeCompare(b))
        .map((f) => `docs/${f}`);
      const docs: DocEntry[] = [...files, "NOTES.md"].map((rel) => {
        const full = path.join(REPO_ROOT, rel);
        const content = readFileSync(full, "utf-8");
        const fallback = rel === "NOTES.md" ? "Lab Notebook" : path.basename(rel, ".md");
        return {
          id: rel,
          title: content.match(/^#\s+(.+)$/m)?.[1].trim() ?? fallback,
          path: rel,
          content,
          updatedAt: statSync(full).mtime.toISOString(),
        };
      });
      return json({ docs });
    }

    if (url.pathname === "/api/source" && req.method === "GET") {
      const kind = url.searchParams.get("kind") ?? "";
      if (!Object.hasOwn(SOURCE_FILES_BY_KIND, kind)) {
        return json({ error: "Unknown script kind" }, 404);
      }
      const files: SourceFileEntry[] = SOURCE_FILES_BY_KIND[kind as JobKind].map((rel) => {
        const content = readFileSync(path.join(REPO_ROOT, rel), "utf-8");
        return { path: rel, content, lines: content.split("\n").length };
      });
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
        const job = startJob((await req.json()) as Record<string, unknown>);
        return json({ job, snapshot: getJobsSnapshot() }, 201);
      } catch (err) {
        const status = err instanceof HttpError ? err.status : 400;
        return json({ error: err instanceof Error ? err.message : String(err) }, status);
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
          pollTimer ??= setInterval(poll, 2000);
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
