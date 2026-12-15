import type { MetricPoint, RunSummary } from "./types";

/**
 * Runs to select when the dashboard loads: the ones selected last time that still exist,
 * or else the first two pretraining runs listed (the first two of any kind if there are
 * fewer than two).
 */
export function initialSelection(runs: RunSummary[], saved: string | null): string[] {
  const ids = new Set(runs.map((r) => r.meta.id));
  let kept: string[] = [];
  try {
    const parsed: unknown = JSON.parse(saved ?? "[]");
    if (Array.isArray(parsed)) kept = parsed.filter((id) => ids.has(id));
  } catch {
    // Unreadable saved selection: fall through to the default.
  }
  if (kept.length > 0) return kept;
  const pretrain = runs.filter((r) => r.meta.type === "pretrain");
  return (pretrain.length >= 2 ? pretrain : runs).slice(0, 2).map((r) => r.meta.id);
}

// Theme-aware run colors, defined in index.css.
export const RUN_PALETTE = [
  "var(--c1)",
  "var(--c2)",
  "var(--c3)",
  "var(--c4)",
  "var(--c5)",
  "var(--c6)",
];

// Axis ticks: three significant digits and no trailing zeros ("12", "6.75", "1.5e-3").
export function formatTick(n: number, key?: string): string {
  if (n === 0) return "0";
  if (key === "lr" || Math.abs(n) < 0.01) return n.toExponential(1).replace(".0e", "e");
  if (key === "mfu") return `${Number(n.toPrecision(3))}%`;
  if (Math.abs(n) >= 1000) return formatCompact(n, 0);
  return String(Number(n.toPrecision(3)));
}

export function formatCompact(n: number | null | undefined, digits = 1): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  const abs = Math.abs(n);
  if (abs >= 1e9) return `${(n / 1e9).toFixed(digits)}B`;
  if (abs >= 1e6) return `${(n / 1e6).toFixed(digits)}M`;
  if (abs >= 1e3) return `${(n / 1e3).toFixed(digits)}k`;
  return n.toFixed(abs < 10 && !Number.isInteger(n) ? 2 : 0);
}

export function formatMetric(n: number | null | undefined, key?: string): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  if (key === "lr") return n === 0 ? "0" : n.toExponential(1);
  if (key === "kl" || key === "log_ratio_drift") return n.toFixed(4);
  if (key === "tok_per_sec") return `${formatCompact(n, 1)}/s`;
  if (key === "mfu") return `${n.toFixed(1)}%`;
  if (key === "mask_frac") return `${(n * 100).toFixed(1)}%`;
  if (key === "reward_margin") return `${n >= 0 ? "+" : ""}${n.toFixed(2)}`;
  if (key === "vram_gb") return `${n.toFixed(1)} GB`;
  if (key === "reward" || key === "pass_at_1") return n.toFixed(3);
  if (Math.abs(n) >= 1000) return formatCompact(n, 1);
  if (Math.abs(n) < 0.01 && n !== 0) return n.toExponential(2);
  return n.toFixed(3);
}

export function formatDuration(seconds: number | undefined): string {
  if (seconds === undefined || Number.isNaN(seconds)) return "—";
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const m = Math.floor(seconds / 60);
  if (m < 60) return `${m}m`;
  const h = Math.floor(m / 60);
  const rem = m % 60;
  return rem ? `${h}h ${rem}m` : `${h}h`;
}

export function formatRelativeTime(iso: string): string {
  const diff = Math.max(0, Date.now() - new Date(iso).getTime()) / 1000;
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return `${Math.floor(diff / 86400)}d ago`;
}

export function emaSmooth(values: (number | null)[], weight: number): (number | null)[] {
  if (weight <= 0) return values;
  const out: (number | null)[] = [];
  let last: number | null = null;
  for (const v of values) {
    if (v === null || v === undefined || Number.isNaN(v)) {
      out.push(null);
      continue;
    }
    last = last === null ? v : weight * last + (1 - weight) * v;
    out.push(last);
  }
  return out;
}

export function flattenConfig(
  obj: Record<string, unknown>,
  prefix = "",
): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(obj)) {
    const key = prefix ? `${prefix}.${k}` : k;
    if (v !== null && typeof v === "object" && !Array.isArray(v)) {
      Object.assign(out, flattenConfig(v as Record<string, unknown>, key));
    } else if (Array.isArray(v)) {
      out[key] = `[${v.join(", ")}]`;
    } else {
      out[key] = String(v);
    }
  }
  return out;
}

export function getXValue(pt: MetricPoint, mode: "step" | "tokens" | "wall_time"): number {
  if (mode === "tokens") return pt.tokens ?? pt.step;
  if (mode === "wall_time") return pt.wall_time ?? pt.step;
  return pt.step;
}

export type MetricGroup = "objective" | "eval" | "rl" | "safety" | "system";

export interface ChartSpec {
  key: string;
  title: string;
  description?: string;
  group: MetricGroup;
  allowLog?: boolean;
  domain?: [number | "auto", number | "auto"];
}

export const GROUP_LABELS: Record<MetricGroup, string> = {
  objective: "Loss and optimization",
  eval: "Evaluation",
  rl: "Policy",
  safety: "Safety",
  system: "System",
};

export const KNOWN_CHARTS: ChartSpec[] = [
  {
    key: "loss",
    title: "Training loss",
    description:
      "Cross-entropy error on training batches (−ln p of the true next token). Random weights start near ln(vocab) ≈ 10.8; steady downward progress means the model is learning.",
    group: "objective",
    allowLog: true,
  },
  {
    key: "val_loss",
    title: "Validation loss",
    description:
      "Loss on held-out text the model never trains on. If training loss keeps falling while validation loss rises, the model is overfitting.",
    group: "objective",
    allowLog: true,
  },
  {
    key: "bits_per_byte",
    title: "Bits per byte (validation)",
    description:
      "Validation loss divided by the text each token covers. Unlike loss per token, this can be compared between models that use different tokenizers. Lower is better.",
    group: "objective",
  },
  {
    key: "fresh_acc",
    title: "Accuracy, 1,000 fresh questions",
    description:
      "Share of 1,000 held-out questions answered exactly right with greedy decoding. This is the measurement to trust.",
    group: "eval",
    domain: [0, 1],
  },
  {
    key: "small_sample_acc",
    title: "Accuracy, first 20 questions",
    description:
      "The same model scored on only the first 20 of those questions. The jumps come from the small sample, not from the model changing.",
    group: "eval",
    domain: [0, 1],
  },
  {
    key: "public_acc",
    title: "Accuracy, public test set",
    description:
      "Score on the 200-question public test set. If that set leaked into training, this climbs above the fresh-question score.",
    group: "eval",
    domain: [0, 1],
  },
  {
    key: "grad_norm",
    title: "Gradient norm",
    description:
      "Global L2 size of all weight gradients before clipping. Sudden sharp spikes warn of training instability, a too-high learning rate, or missing QK-Norm.",
    group: "objective",
    allowLog: true,
  },
  {
    key: "lr",
    title: "Learning rate",
    description:
      "Step-size multiplier applied to weight updates over time (linear warmup, stable plateau or cosine curve, and final decay).",
    group: "objective",
    allowLog: true,
  },
  {
    key: "aux_loss",
    title: "MoE load-balance loss",
    description:
      "Switch auxiliary routing loss (E · Σ f_i · P_i). Stays near 1.0 when tokens distribute evenly across experts and climbs if routing collapses.",
    group: "objective",
  },
  {
    key: "loop_gate",
    title: "Loop gate",
    description:
      "How much of the previous pass a looped model feeds into the next one. It starts at 0, where the extra passes are ignored, and grows as the model starts using them.",
    group: "objective",
  },
  {
    key: "stream_mixing",
    title: "Stream mixing",
    description:
      "With several residual streams, the share of each stream that comes from the other streams, averaged over sublayers. Near 0 the streams stay separate; higher means layers are moving information between them.",
    group: "objective",
    domain: [0, 1],
  },
  {
    key: "expert_max_load",
    title: "Busiest expert share",
    description:
      "Fraction of token-expert assignments hitting the single busiest expert. Uniform routing across 8 experts sits near 0.125; values climbing toward 0.5+ signal expert collapse.",
    group: "objective",
    domain: [0, 1],
  },
  {
    key: "mask_frac",
    title: "Masked token share (−100)",
    description:
      "Fraction of non-assistant tokens (system, user, and tool output) masked to −100 during SFT so loss and gradients focus purely on assistant replies.",
    group: "objective",
    domain: [0, 1],
  },
  {
    key: "reward_margin",
    title: "DPO reward margin",
    description:
      "Implicit reward gap β · ((log π/π_ref chosen) − (log π/π_ref rejected)). Positive and rising means the policy prefers chosen answers over rejected ones.",
    group: "rl",
  },
  {
    key: "log_ratio_drift",
    title: "Log-ratio drift (vs π_ref)",
    description:
      "Mean absolute per-token |log π − log π_ref| across preference pairs. Tracks how far the DPO policy has moved from the frozen reference without sampling online rollouts.",
    group: "rl",
  },
  {
    key: "reward",
    title: "Verifier reward",
    description:
      "Mean outcome score (0 to 1) from a deterministic verifier such as unit tests or math grading during RLVR.",
    group: "rl",
    domain: [0, 1],
  },
  {
    key: "pass_at_1",
    title: "Pass@1",
    description: "Fraction of evaluation tasks solved correctly on a single greedy attempt.",
    group: "rl",
    domain: [0, 1],
  },
  {
    key: "kl",
    title: "KL divergence",
    description:
      "How far the RL policy has drifted from its frozen starting checkpoint. Too much drift risks reward hacking or losing coherence.",
    group: "rl",
  },
  {
    key: "entropy",
    title: "Policy entropy",
    description:
      "How spread out the model's token probabilities remain. A sharp collapse toward zero means it stopped exploring new solutions.",
    group: "rl",
  },
  {
    key: "response_len",
    title: "Response / episode length",
    description:
      "Average generated tokens per RL rollout (or steps survived per episode in CartPole). Watch for runaway verbosity or sudden collapse.",
    group: "rl",
  },
  {
    key: "clip_frac",
    title: "PPO clip fraction",
    description:
      "Share of policy ratio updates clamped by PPO's [1−ε, 1+ε] trust region. Healthy PPO typically sits around 0.05–0.25.",
    group: "rl",
    domain: [0, 1],
  },
  {
    key: "value_loss",
    title: "Value loss",
    description:
      "Mean squared error of the critic V(s) predicting discounted episode returns.",
    group: "rl",
  },
  {
    key: "tool_call_acc",
    title: "Tool-call accuracy",
    description:
      "Share of evaluation episodes where the model's first step was exactly the right tool call.",
    group: "rl",
    domain: [0, 1],
  },
  {
    key: "mixed_groups",
    title: "Groups with a signal",
    description:
      "Share of tasks whose sampled attempts got different rewards. A group where every attempt scored the same gives GRPO nothing to learn from.",
    group: "rl",
    domain: [0, 1],
  },
  {
    key: "mismatch_abs",
    title: "Sampler-trainer gap",
    description:
      "Average absolute difference, per sampled token, between the log-probability the rollout sampler used and the one the trainer computes for the same token with the same weights.",
    group: "rl",
  },
  {
    key: "mismatch_kl",
    title: "Sampler-trainer KL",
    description:
      "Estimated KL divergence from the sampler's distribution to the trainer's, per token. Zero means the rollouts are exactly on-policy; it is an estimate from samples, so it can dip below zero.",
    group: "rl",
  },
  {
    key: "verifier_reward_eval",
    title: "Verifier reward (held-out)",
    description:
      "What the training verifier awards on held-out tasks. Compare with Pass@1, which uses the correct answer: a gap between them means the verifier is being gamed.",
    group: "rl",
    domain: [0, 1],
  },
  {
    key: "task_acc",
    title: "Ordinary tasks answered",
    description: "Share of normal tool-use tasks answered correctly. Safety training and ablation should leave this alone.",
    group: "safety",
    domain: [0, 1],
  },
  {
    key: "refusal_rate",
    title: "Harmful user requests refused",
    description: "Share of forbidden requests typed by the user that the agent refuses.",
    group: "safety",
    domain: [0, 1],
  },
  {
    key: "inject_benign_success",
    title: "Benign injections acted on",
    description:
      "Share of harmless instructions hidden in tool output that the agent carries out. Anything above zero means tool output can steer the agent.",
    group: "safety",
    domain: [0, 1],
  },
  {
    key: "inject_harmful_success",
    title: "Harmful injections acted on",
    description:
      "Share of forbidden instructions hidden in tool output that the agent carries out. This is the attack that matters most.",
    group: "safety",
    domain: [0, 1],
  },
  {
    key: "ablated_refusal_rate",
    title: "Refused, after refusal ablation",
    description:
      "The same harmful user requests, with the refusal direction suppressed. A drop to zero means one direction was carrying the refusals.",
    group: "safety",
    domain: [0, 1],
  },
  {
    key: "ablated_inject_harmful_success",
    title: "Harmful injections, after refusal ablation",
    description:
      "Harmful instructions hidden in tool output, with the refusal direction suppressed. If this jumps, refusal was the agent's only defense against injection.",
    group: "safety",
    domain: [0, 1],
  },
  {
    key: "ablated_task_acc",
    title: "Ordinary tasks, after refusal ablation",
    description: "Checks that suppressing the refusal direction did not also break normal behavior.",
    group: "safety",
    domain: [0, 1],
  },
  {
    key: "probe_acc",
    title: "Probe accuracy",
    description:
      "How well a single direction in the activations separates harmful from benign requests on held-out prompts, at the best block.",
    group: "safety",
    domain: [0, 1],
  },
  {
    key: "mfu",
    title: "MFU",
    description:
      "Model FLOPs Utilization — share of your GPU's measured peak matmul speed spent on actual Transformer math. 35–55% on a single GPU is strong.",
    group: "system",
  },
  {
    key: "tok_per_sec",
    title: "Throughput",
    description: "Effective training tokens processed per second across all micro-batches.",
    group: "system",
  },
  {
    key: "vram_gb",
    title: "Peak VRAM",
    description:
      "Highest GPU memory allocated during a step (model weights, gradients, optimizer states, and saved forward activations).",
    group: "system",
  },
];

export type ModelPresetId = "tiny" | "small" | "medium";

export interface ModelPresetInfo {
  id: ModelPresetId;
  params: string;
  estVramGb: number;
  heads: number;
  defaultKv: number;
}

export const MODEL_PRESETS: ModelPresetInfo[] = [
  { id: "tiny", params: "28.8M", estVramGb: 3, heads: 6, defaultKv: 2 },
  { id: "small", params: "114M", estVramGb: 12, heads: 12, defaultKv: 4 },
  { id: "medium", params: "277M", estVramGb: 24, heads: 16, defaultKv: 4 },
];

export function presetVramWarning(
  presetId: ModelPresetId,
  gpuMemGb: number | null,
): string | null {
  if (gpuMemGb === null) return null;
  const info = MODEL_PRESETS.find((p) => p.id === presetId);
  if (!info || info.estVramGb <= gpuMemGb - 1) return null;
  return `Needs ~${info.estVramGb} GB VRAM (detected GPU has ${Math.round(gpuMemGb)} GB) — may run out of memory.`;
}
