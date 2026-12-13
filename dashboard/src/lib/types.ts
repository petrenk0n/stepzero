export interface RunMeta {
  id: string;
  name: string;
  type: "pretrain" | "sft" | "dpo" | "rlvr" | "safety" | string;
  status: "running" | "completed" | "failed" | string;
  tags: string[];
  host?: string;
  git_sha?: string | null;
  created_at: string;
  updated_at: string;
}

export interface MetricPoint {
  step: number;
  tokens?: number;
  wall_time?: number;
  ts?: number;
  [key: string]: number | undefined;
}

export interface RolloutTurn {
  role: "user" | "assistant" | "tool" | "system" | string;
  content: string;
  tool_call?: string;
  masked?: boolean;
}

export interface SampleEntry {
  step: number;
  ts?: number;
  prompt: string;
  completion: string;
  reward?: number;
  kl?: number;
  advantage?: number;
  turns?: RolloutTurn[];
  meta?: Record<string, unknown>;
}

export interface RunSummary {
  meta: RunMeta;
  config: Record<string, unknown>;
  metricKeys: string[];
  numPoints: number;
  numSamples: number;
  latest: MetricPoint | null;
  bestLoss: number | null;
  bestValLoss: number | null;
  bestReward: number | null;
}

export interface RunDetail {
  meta: RunMeta;
  config: Record<string, unknown>;
  metrics: MetricPoint[];
  samples: SampleEntry[];
  logs: string[];
  hasModel?: boolean;
  /** Present when the saved model is a chat model from the post-training lessons. */
  chat?: { tools: boolean; examples: string[] };
}

export interface GpuStatus {
  host: string;
  platform: string;
  available: boolean;
  name: string;
  driver?: string;
  utilPct: number;
  memUsedGb: number;
  memTotalGb: number;
  ramUsedGb: number;
  ramTotalGb: number;
  tempC: number;
  powerW: number;
  powerLimitW: number;
  clockMhz: number;
  ts: number;
}

export interface DocEntry {
  id: string;
  title: string;
  path: string;
  content: string;
  updatedAt: string;
}

export type JobKind =
  | "verify_model"
  | "bench_gpu"
  | "bench_kv_cache"
  | "train_m1"
  | "train_ppo"
  | "train_sft"
  | "train_dpo"
  | "train_grpo"
  | "train_safety"
  | "train_tokenizer"
  | "eval_study"
  | "data_study"
  | "train_instruct";
export type JobStatus = "running" | "completed" | "failed" | "stopped";

export interface SourceFileEntry {
  path: string;
  content: string;
  lines: number;
}

export interface JobRecord {
  id: string;
  kind: JobKind;
  label: string;
  command: string;
  status: JobStatus;
  exitCode: number | null;
  startedAt: string;
  endedAt: string | null;
  runId: string | null;
  runName: string | null;
  output: string[];
}

export interface JobsSnapshot {
  readOnly: boolean;
  activeJobId: string | null;
  jobs: JobRecord[];
}
