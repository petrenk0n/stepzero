import { AlertTriangle, ChevronDown, ChevronRight, Play, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Switch } from "@/components/ui/switch";
import { MODEL_PRESETS, type ModelPresetId, presetVramWarning } from "@/lib/format";
import { cn } from "@/lib/utils";

interface NewRunModalProps {
  open: boolean;
  defaultPreset: ModelPresetId;
  gpuMemGb: number | null;
  busy: boolean;
  onClose: () => void;
  onLaunch: (payload: Record<string, unknown>) => Promise<void>;
}

const STEP_CHOICES = [100, 200, 500, 1000];

export function NewRunModal({
  open,
  defaultPreset,
  gpuMemGb,
  busy,
  onClose,
  onLaunch,
}: NewRunModalProps) {
  const [preset, setPreset] = useState<ModelPresetId>(defaultPreset);
  const [optim, setOptim] = useState<"adamw" | "muon">("adamw");
  const [steps, setSteps] = useState<number>(200);
  const [name, setName] = useState<string>(`m1-${defaultPreset}-adamw`);
  const [customName, setCustomName] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [dataset, setDataset] = useState<"fineweb-edu" | "tinystories">("fineweb-edu");
  const [schedule, setSchedule] = useState<"wsd" | "cosine">("wsd");
  const [lr, setLr] = useState<string>("0.0006");
  const [qkNorm, setQkNorm] = useState<boolean>(true);
  const [kvHeads, setKvHeads] = useState<number>(
    MODEL_PRESETS.find((p) => p.id === defaultPreset)?.defaultKv ?? 4,
  );
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const presetInfo = MODEL_PRESETS.find((p) => p.id === preset) ?? MODEL_PRESETS[1];
  const vramWarning = presetVramWarning(preset, gpuMemGb);

  useEffect(() => {
    if (open) {
      setPreset(defaultPreset);
      const info = MODEL_PRESETS.find((p) => p.id === defaultPreset) ?? MODEL_PRESETS[1];
      setKvHeads(info.defaultKv);
      setCustomName(false);
      setName(`m1-${defaultPreset}-${optim}`);
      setError(null);
    }
  }, [open, defaultPreset]);

  useEffect(() => {
    if (!customName) {
      const suffix = !qkNorm ? "-no-qknorm" : kvHeads === presetInfo.heads ? "-mha" : "";
      setName(`m1-${preset}-${optim}${suffix}`);
    }
  }, [preset, optim, qkNorm, kvHeads, presetInfo.heads, customName]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const commandPreview = useMemo(() => {
    const parts = [
      "PYTHONPATH=. python scripts/train_m1.py",
      `--preset ${preset}`,
      `--name ${name.trim() || `m1-${preset}-${optim}`}`,
      `--optim ${optim}`,
      `--steps ${steps}`,
    ];
    if (dataset !== "fineweb-edu") parts.push(`--dataset ${dataset}`);
    if (schedule !== "wsd") parts.push(`--schedule ${schedule}`);
    if (lr.trim() && Number(lr) !== 0.0006) parts.push(`--lr ${lr.trim()}`);
    if (!qkNorm) parts.push("--no-qk-norm");
    if (kvHeads !== presetInfo.defaultKv) parts.push(`--n-kv-heads ${kvHeads}`);
    return parts.join(" ");
  }, [preset, name, optim, steps, dataset, schedule, lr, qkNorm, kvHeads, presetInfo.defaultKv]);

  if (!open) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const payload: Record<string, unknown> = {
        kind: "train_m1",
        preset,
        optim,
        steps,
        name: name.trim(),
        dataset,
        schedule,
        qk_norm: qkNorm,
      };
      if (lr.trim()) payload.lr = Number(lr);
      if (kvHeads !== presetInfo.defaultKv) payload.n_kv_heads = kvHeads;
      await onLaunch(payload);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div className="fixed inset-0 bg-black/50 backdrop-blur-xs" onClick={onClose} />
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="new-run-title"
        className="relative z-10 w-full max-w-lg overflow-hidden rounded-xl border border-border bg-card shadow-2xl"
      >
        <div className="flex items-center justify-between border-b border-border px-5 py-4">
          <div>
            <h2 id="new-run-title" className="text-[15px] font-semibold tracking-[-0.02em]">
              New training run
            </h2>
            <p className="mt-0.5 text-[12.5px] text-muted-foreground">
              Runs <code className="font-mono text-foreground">scripts/train_m1.py</code> locally and streams into Metrics.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="rounded-md p-1 text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 px-5 py-4">
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[12px]">
              <label className="font-medium text-muted-foreground">Model preset</label>
              {gpuMemGb !== null && (
                <span className="font-mono text-[11px] text-muted-foreground">
                  {Math.round(gpuMemGb)} GB GPU detected
                </span>
              )}
            </div>
            <div className="grid grid-cols-3 gap-2">
              {MODEL_PRESETS.map((p) => {
                const isRec = p.id === defaultPreset;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      setPreset(p.id);
                      setKvHeads(p.defaultKv);
                    }}
                    className={cn(
                      "rounded-lg border px-3 py-2 text-left transition-colors",
                      preset === p.id
                        ? "border-foreground/50 bg-secondary text-foreground"
                        : "border-border bg-background text-muted-foreground hover:text-foreground",
                    )}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="font-mono text-[12.5px] font-medium text-foreground">
                        {p.id}
                      </span>
                      {isRec && (
                        <span className="rounded bg-muted px-1.5 py-px font-mono text-[10px] text-muted-foreground">
                          Rec
                        </span>
                      )}
                    </div>
                    <div className="mt-0.5 font-mono text-[11px] text-muted-foreground">
                      ~{p.params} · ~{p.estVramGb} GB
                    </div>
                  </button>
                );
              })}
            </div>
            {vramWarning && (
              <div className="flex items-center gap-2 rounded-md border border-warn/30 bg-warn/10 px-3 py-2 text-[12px] text-warn">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                <span>{vramWarning}</span>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="space-y-1.5">
              <div className="flex h-5 items-center">
                <label className="text-[12px] font-medium text-muted-foreground">Optimizer</label>
              </div>
              <div className="grid h-9 grid-cols-2 items-center rounded-md border border-border bg-background p-0.5">
                {(["adamw", "muon"] as const).map((opt) => (
                  <button
                    key={opt}
                    type="button"
                    onClick={() => setOptim(opt)}
                    className={cn(
                      "h-full rounded-[4px] font-mono text-[12.5px] transition-colors",
                      optim === opt
                        ? "bg-secondary font-medium text-foreground"
                        : "text-muted-foreground hover:text-foreground",
                    )}
                  >
                    {opt === "adamw" ? "AdamW" : "Muon"}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex h-5 items-center justify-between gap-2">
                <label htmlFor="run-steps" className="text-[12px] font-medium text-muted-foreground">
                  Steps
                </label>
                <div className="flex items-center gap-1">
                  {STEP_CHOICES.map((n) => (
                    <button
                      key={n}
                      type="button"
                      onClick={() => setSteps(n)}
                      className={cn(
                        "h-5 rounded border px-1.5 font-mono text-[10.5px] leading-none transition-colors",
                        steps === n
                          ? "border-input bg-secondary text-foreground"
                          : "border-border text-muted-foreground hover:text-foreground",
                      )}
                    >
                      {n}
                    </button>
                  ))}
                </div>
              </div>
              <input
                id="run-steps"
                type="number"
                min={10}
                max={5000}
                value={steps}
                onChange={(e) => setSteps(Math.max(10, Number(e.target.value) || 100))}
                className="h-9 w-full rounded-md border border-border bg-background px-3 font-mono text-[13px] text-foreground focus:border-input focus:ring-2 focus:ring-ring focus:outline-none"
              />
            </div>
          </div>

          <div className="space-y-1.5">
            <label htmlFor="run-name" className="text-[12px] font-medium text-muted-foreground">
              Run name
            </label>
            <input
              id="run-name"
              type="text"
              value={name}
              onChange={(e) => {
                setName(e.target.value);
                setCustomName(true);
              }}
              placeholder="m1-small-adamw"
              className="h-9 w-full rounded-md border border-border bg-background px-3 font-mono text-[13px] text-foreground focus:border-input focus:ring-2 focus:ring-ring focus:outline-none"
            />
          </div>

          <div className="rounded-lg border border-border bg-background/60">
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="flex w-full items-center justify-between px-3.5 py-2.5 text-[12.5px] font-medium text-muted-foreground transition-colors hover:text-foreground"
            >
              <span>Ablation &amp; advanced options</span>
              {showAdvanced ? (
                <ChevronDown className="h-4 w-4" />
              ) : (
                <ChevronRight className="h-4 w-4" />
              )}
            </button>

            {showAdvanced && (
              <div className="space-y-3 border-t border-border px-3.5 py-3 text-[12.5px]">
                <div className="grid grid-cols-2 gap-3">
                  <div className="space-y-1">
                    <label htmlFor="run-lr" className="text-[11.5px] text-muted-foreground">
                      Learning rate
                    </label>
                    <input
                      id="run-lr"
                      type="text"
                      value={lr}
                      onChange={(e) => setLr(e.target.value)}
                      className="h-8 w-full rounded-md border border-border bg-background px-2.5 font-mono text-[12.5px] text-foreground focus:outline-none focus:ring-2 focus:ring-ring"
                    />
                  </div>

                  <div className="space-y-1">
                    <label htmlFor="run-kv" className="text-[11.5px] text-muted-foreground">
                      KV heads (GQA / MHA)
                    </label>
                    <select
                      id="run-kv"
                      value={kvHeads}
                      onChange={(e) => setKvHeads(Number(e.target.value))}
                      className="h-8 w-full rounded-md border border-border bg-background px-2 font-mono text-[12.5px] text-foreground focus:outline-none focus:ring-2 focus:ring-ring"
                    >
                      {Array.from({ length: presetInfo.heads }, (_, i) => i + 1)
                        .filter((k) => presetInfo.heads % k === 0)
                        .map((k) => (
                        <option key={k} value={k}>
                          {k} KV {k === presetInfo.heads ? "(MHA 1:1)" : `(GQA ${presetInfo.heads / k}:1)`}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="space-y-1">
                    <label htmlFor="run-dataset" className="text-[11.5px] text-muted-foreground">
                      Dataset
                    </label>
                    <select
                      id="run-dataset"
                      value={dataset}
                      onChange={(e) => setDataset(e.target.value as "fineweb-edu" | "tinystories")}
                      className="h-8 w-full rounded-md border border-border bg-background px-2 font-mono text-[12.5px] text-foreground focus:outline-none focus:ring-2 focus:ring-ring"
                    >
                      <option value="fineweb-edu">fineweb-edu</option>
                      <option value="tinystories">tinystories</option>
                    </select>
                  </div>

                  <div className="space-y-1">
                    <label htmlFor="run-schedule" className="text-[11.5px] text-muted-foreground">
                      LR schedule
                    </label>
                    <select
                      id="run-schedule"
                      value={schedule}
                      onChange={(e) => setSchedule(e.target.value as "wsd" | "cosine")}
                      className="h-8 w-full rounded-md border border-border bg-background px-2 font-mono text-[12.5px] text-foreground focus:outline-none focus:ring-2 focus:ring-ring"
                    >
                      <option value="wsd">WSD</option>
                      <option value="cosine">Cosine</option>
                    </select>
                  </div>
                </div>

                <label className="flex cursor-pointer items-center justify-between pt-1">
                  <span className="text-muted-foreground">
                    QK-Norm <span className="text-[11.5px]">(turn off to reproduce attention spikes)</span>
                  </span>
                  <Switch checked={qkNorm} onCheckedChange={setQkNorm} />
                </label>
              </div>
            )}
          </div>

          <div className="rounded-lg border border-border bg-background px-3 py-2 font-mono text-[11.5px] text-muted-foreground">
            <div className="leading-5 break-words">{commandPreview}</div>
          </div>

          {error && (
            <div className="rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-[12.5px] text-destructive">
              {error}
            </div>
          )}

          <div className="flex items-center justify-end gap-2 border-t border-border pt-3">
            <button
              type="button"
              onClick={onClose}
              className="h-9 rounded-md border border-border px-3.5 text-[13px] text-muted-foreground transition-colors hover:text-foreground"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={busy || submitting}
              className="inline-flex h-9 items-center gap-1.5 rounded-md bg-foreground px-4 text-[13px] font-medium text-background transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              <span>{busy ? "Job already running" : submitting ? "Starting…" : "Start run"}</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
