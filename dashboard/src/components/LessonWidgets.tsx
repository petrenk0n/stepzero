import { memo, useMemo, useState } from "react";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";

function WidgetShell({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="my-6 rounded-xl border border-border bg-background p-5 sm:p-6">
      <div className="mb-4 flex items-start justify-between gap-4">
        <div>
          <div className="text-[14px] font-medium text-foreground">{title}</div>
          {subtitle && <div className="mt-1 text-[13px] text-muted-foreground">{subtitle}</div>}
        </div>
        <span className="shrink-0 rounded border border-border bg-muted/40 px-2 py-0.5 font-mono text-[10.5px] text-muted-foreground">
          In-browser
        </span>
      </div>
      {children}
    </div>
  );
}

function ControlSlider({
  label,
  value,
  display,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  display: string;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-[11.5px]">
        <span className="text-muted-foreground">{label}</span>
        <span className="font-mono font-medium text-foreground tabular-nums">{display}</span>
      </div>
      <Slider
        value={[value]}
        min={min}
        max={max}
        step={step}
        onValueChange={([v]) => onChange(v ?? value)}
      />
    </div>
  );
}

const LossBowlWidget = memo(function LossBowlWidget() {
  const [lr, setLr] = useState(0.2);
  const [steps, setSteps] = useState(6);
  const [startW, setStartW] = useState(-1.0);

  const { path, exploded } = useMemo(() => {
    let w = startW;
    const pts: { w: number; loss: number; grad: number }[] = [
      { w, loss: (w - 3) ** 2, grad: 2 * (w - 3) },
    ];
    let blew = false;
    for (let i = 0; i < steps; i++) {
      const grad = 2 * (w - 3);
      w = w - lr * grad;
      const loss = (w - 3) ** 2;
      pts.push({ w, loss, grad: 2 * (w - 3) });
      if (Math.abs(w) > 50) {
        blew = true;
        break;
      }
    }
    return { path: pts, exploded: blew };
  }, [lr, steps, startW]);

  const W = 640;
  const H = 230;
  const pl = 42;
  const pr = 18;
  const pt = 24;
  const pb = 30;
  const sx = (v: number) => pl + ((Math.max(-3, Math.min(9, v)) + 3) / 12) * (W - pl - pr);
  const sy = (v: number) => H - pb - (Math.max(0, Math.min(36, v)) / 36) * (H - pt - pb);

  const curvePts = useMemo(
    () =>
      Array.from({ length: 121 }, (_, i) => {
        const x = -3 + i * 0.1;
        return `${sx(x).toFixed(1)},${sy((x - 3) ** 2).toFixed(1)}`;
      }).join(" "),
    [],
  );

  const last = path[path.length - 1];
  const diverging = exploded || lr >= 1.0;
  const converged = !diverging && Math.abs(last.w - 3) < 0.05;
  const accent = diverging ? "var(--destructive)" : "var(--good)";

  return (
    <WidgetShell
      title="Loss bowl — L(w) = (w − 3)²"
      subtitle="Try lr = 0.04 (slow), 0.25 (smooth), 0.90 (oscillates), and 1.06 (diverges)."
    >
      <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <ControlSlider
          label="Learning Rate (lr)"
          value={lr}
          display={lr.toFixed(2)}
          min={0.02}
          max={1.12}
          step={0.02}
          onChange={setLr}
        />
        <ControlSlider
          label="Gradient Steps"
          value={steps}
          display={String(steps)}
          min={0}
          max={20}
          step={1}
          onChange={setSteps}
        />
        <ControlSlider
          label="Starting Weight (w₀)"
          value={startW}
          display={startW.toFixed(1)}
          min={-1.5}
          max={7.5}
          step={0.5}
          onChange={setStartW}
        />
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full rounded-lg border border-border bg-card font-mono"
      >
        <line
          x1={sx(3)}
          y1={pt}
          x2={sx(3)}
          y2={H - pb}
          stroke="var(--border)"
          strokeDasharray="3 3"
        />
        <line x1={pl} y1={H - pb} x2={W - pr} y2={H - pb} stroke="var(--border)" />
        <polyline fill="none" stroke="var(--c1)" strokeWidth={2.2} points={curvePts} opacity={0.85} />
        {path.slice(0, -1).map((p, i) => (
          <line
            key={i}
            x1={sx(p.w)}
            y1={sy(p.loss)}
            x2={sx(path[i + 1].w)}
            y2={sy(path[i + 1].loss)}
            stroke={accent}
            strokeWidth={1.8}
            strokeDasharray="4 3"
            opacity={0.85}
          />
        ))}
        {path.map((p, i) => {
          const isLast = i === path.length - 1;
          return (
            <circle
              key={i}
              cx={sx(p.w)}
              cy={sy(p.loss)}
              r={isLast ? 6 : 3}
              fill={isLast ? accent : "var(--c1)"}
              stroke="var(--card)"
              strokeWidth={1.5}
            />
          );
        })}
        <text x={sx(3)} y={H - 8} fill="var(--muted-foreground)" fontSize={10.5} textAnchor="middle">
          optimal w = 3.0
        </text>
        <text x={pl} y={16} fill="var(--muted-foreground)" fontSize={10.5}>
          Loss L(w)
        </text>
        <text x={W - pr} y={16} fill={accent} fontSize={11} textAnchor="end">
          {diverging
            ? "EXPLODING (lr ≥ 1.0 overshoots wider every step)"
            : converged
              ? "CONVERGED at minimum w ≈ 3.0"
              : "Stepping downhill"}
        </text>
      </svg>

      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[11.5px] text-muted-foreground tabular-nums">
        <span>
          step <strong className="text-foreground">{path.length - 1}</strong>
        </span>
        <span>
          w = <strong className="text-foreground">{last.w.toFixed(3)}</strong>
        </span>
        <span>
          loss = <strong className="text-foreground">{last.loss.toFixed(4)}</strong>
        </span>
        <span>
          next grad ={" "}
          <strong className="text-foreground">
            {last.grad >= 0 ? "+" : ""}
            {last.grad.toFixed(3)}
          </strong>
        </span>
      </div>
    </WidgetShell>
  );
});

const XS = [-2.0, -1.4, -0.8, -0.2, 0.4, 1.0, 1.6, 2.2];
const YS = [-2.8, -1.9, -0.5, 0.7, 1.9, 2.8, 4.3, 5.2];

const LinearFitWidget = memo(function LinearFitWidget() {
  const [steps, setSteps] = useState(12);
  const [lr, setLr] = useState(0.08);

  const { w, b, wg, bg, losses } = useMemo(() => {
    let curW = -0.6;
    let curB = -1.2;
    let lastWg = 0;
    let lastBg = 0;
    const hist: number[] = [];

    for (let s = 0; s <= steps; s++) {
      let mse = 0;
      let dW = 0;
      let dB = 0;
      for (let i = 0; i < XS.length; i++) {
        const err = curW * XS[i] + curB - YS[i];
        mse += err * err;
        dW += 2 * err * XS[i];
        dB += 2 * err;
      }
      mse /= XS.length;
      dW /= XS.length;
      dB /= XS.length;
      hist.push(mse);
      if (s < steps) {
        lastWg = dW;
        lastBg = dB;
        curW -= lr * dW;
        curB -= lr * dB;
      }
    }
    return { w: curW, b: curB, wg: lastWg, bg: lastBg, losses: hist };
  }, [steps, lr]);

  const W = 640;
  const H = 220;
  const lx = (v: number) => 36 + ((v + 2.5) / 5.2) * 255;
  const ly = (v: number) => 190 - ((v + 4.0) / 10.5) * 155;
  const maxL = Math.max(losses[0] ?? 1, 1);
  const nPts = Math.max(1, losses.length - 1);
  const lossCurve = losses
    .map((l, i) => `${(355 + (i / nPts) * 260).toFixed(1)},${(190 - (Math.min(l, maxL) / maxL) * 148).toFixed(1)}`)
    .join(" ");

  return (
    <WidgetShell
      title="Two-weight gradient descent (y = w·x + b)"
      subtitle="The same 5-step update loop as the 114M model (true line: y = 2.0x + 1.0)."
    >
      <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ControlSlider
          label="Training Steps"
          value={steps}
          display={String(steps)}
          min={0}
          max={50}
          step={1}
          onChange={setSteps}
        />
        <ControlSlider
          label="Learning Rate"
          value={lr}
          display={lr.toFixed(2)}
          min={0.01}
          max={0.25}
          step={0.01}
          onChange={setLr}
        />
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full rounded-lg border border-border bg-card font-mono"
      >
        <text x={36} y={20} fill="var(--foreground)" fontSize={11}>
          Model line (green) vs true (dashed)
        </text>
        <line x1={36} y1={190} x2={295} y2={190} stroke="var(--border)" />
        <line
          x1={lx(-2.4)}
          y1={ly(2 * -2.4 + 1)}
          x2={lx(2.5)}
          y2={ly(2 * 2.5 + 1)}
          stroke="var(--muted-foreground)"
          strokeOpacity={0.4}
          strokeDasharray="4 4"
        />
        <line
          x1={lx(-2.4)}
          y1={ly(w * -2.4 + b)}
          x2={lx(2.5)}
          y2={ly(w * 2.5 + b)}
          stroke="var(--good)"
          strokeWidth={2.4}
        />
        {XS.map((x, i) => (
          <circle key={i} cx={lx(x)} cy={ly(YS[i])} r={4} fill="var(--c1)" />
        ))}

        <line x1={325} y1={14} x2={325} y2={206} stroke="var(--border)" />

        <text x={355} y={20} fill="var(--foreground)" fontSize={11}>
          Loss curve (MSE)
        </text>
        <line x1={355} y1={190} x2={615} y2={190} stroke="var(--border)" />
        <polyline fill="none" stroke="var(--good)" strokeWidth={2.2} points={lossCurve} />
        <text x={355} y={208} fill="var(--muted-foreground)" fontSize={10}>
          step 0
        </text>
        <text x={615} y={208} fill="var(--muted-foreground)" fontSize={10} textAnchor="end">
          step {losses.length - 1}
        </text>
      </svg>

      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[11.5px] text-muted-foreground tabular-nums">
        <span>
          w = <strong className="text-foreground">{w.toFixed(3)}</strong> (target 2.0)
        </span>
        <span>
          b = <strong className="text-foreground">{b.toFixed(3)}</strong> (target 1.0)
        </span>
        <span>
          loss = <strong className="text-foreground">{losses[losses.length - 1].toFixed(4)}</strong>
        </span>
        <span>
          grads ({wg >= 0 ? "+" : ""}
          {wg.toFixed(2)}, {bg >= 0 ? "+" : ""}
          {bg.toFixed(2)})
        </span>
      </div>
    </WidgetShell>
  );
});

const CrossEntropyWidget = memo(function CrossEntropyWidget() {
  const [p, setP] = useState(0.25);
  const ce = -Math.log(p);
  const ppl = 1 / p;

  const W = 640;
  const H = 195;
  const pl = 42;
  const pr = 18;
  const pt = 22;
  const pb = 30;
  const px = (v: number) => pl + v * (W - pl - pr);
  const py = (v: number) => H - pb - (Math.min(v, 5) / 5) * (H - pt - pb);

  const pts = useMemo(
    () =>
      Array.from({ length: 99 }, (_, i) => {
        const prob = (i + 1) / 100;
        return `${px(prob).toFixed(1)},${py(-Math.log(prob)).toFixed(1)}`;
      }).join(" "),
    [],
  );

  return (
    <WidgetShell
      title="Cross-entropy penalty — Loss = −ln(p)"
      subtitle="Drag p toward 0.01 to see how sharply the penalty grows for confident wrong predictions."
    >
      <div className="mb-4 max-w-md">
        <ControlSlider
          label="Probability p assigned to TRUE next token"
          value={p}
          display={`${(p * 100).toFixed(0)}% (p = ${p.toFixed(2)})`}
          min={0.01}
          max={0.99}
          step={0.01}
          onChange={setP}
        />
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full rounded-lg border border-border bg-card font-mono"
      >
        <line x1={pl} y1={H - pb} x2={W - pr} y2={H - pb} stroke="var(--border)" />
        <line
          x1={px(p)}
          y1={py(ce)}
          x2={px(p)}
          y2={H - pb}
          stroke="var(--good)"
          strokeDasharray="3 3"
          opacity={0.65}
        />
        <polyline fill="none" stroke="var(--warn)" strokeWidth={2.4} points={pts} />
        <circle cx={px(p)} cy={py(ce)} r={6} fill="var(--good)" stroke="var(--card)" strokeWidth={1.5} />
        <text x={pl} y={15} fill="var(--muted-foreground)" fontSize={10.5}>
          Loss = −ln(p)
        </text>
        <text x={px(0.5)} y={H - 8} fill="var(--muted-foreground)" fontSize={10.5} textAnchor="middle">
          Probability p assigned to the true next token (0 → 1)
        </text>
      </svg>

      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[11.5px] text-muted-foreground tabular-nums">
        <span>
          loss = <strong className="text-foreground">{ce.toFixed(3)}</strong>
        </span>
        <span>
          perplexity = <strong className="text-foreground">{ppl.toFixed(1)}</strong> (like guessing
          among {ppl.toFixed(1)} equally likely words)
        </span>
      </div>
    </WidgetShell>
  );
});

const ModelSizerWidget = memo(function ModelSizerWidget() {
  const [layers, setLayers] = useState(12);
  const [dModel, setDModel] = useState(768);
  const [kvRatio, setKvRatio] = useState(3); // 1=MHA, 3=GQA 3:1, 4=GQA 4:1
  const [seqLen, setSeqLen] = useState(1024);
  const [tied, setTied] = useState(true);

  const vocab = 50304;
  const headDim = 64;
  const nHeads = Math.max(1, Math.floor(dModel / headDim));
  const nKvHeads = Math.max(1, Math.floor(nHeads / kvRatio));
  const dFf = Math.round(((dModel * 8) / 3) / 64) * 64;

  const embParams = vocab * dModel * (tied ? 1 : 2);
  const attnPerLayer = dModel * dModel * 2 + 2 * dModel * (nKvHeads * headDim);
  const mlpPerLayer = 3 * dModel * dFf;
  const blockParams = layers * (attnPerLayer + mlpPerLayer);
  const totalParams = embParams + blockParams;
  const nonEmbParams = blockParams + (tied ? 0 : vocab * dModel);

  const flopsPerTok = 6 * nonEmbParams + 12 * layers * nHeads * headDim * seqLen;
  const kvCacheMb = (2 * layers * 16 * nKvHeads * seqLen * headDim * 2) / 1e6;
  const mhaKvMb = (2 * layers * 16 * nHeads * seqLen * headDim * 2) / 1e6;

  const embPct = (embParams / totalParams) * 100;
  const attnPct = ((layers * attnPerLayer) / totalParams) * 100;
  const mlpPct = ((layers * mlpPerLayer) / totalParams) * 100;

  return (
    <WidgetShell
      title="ModelConfig sizer & KV-cache calculator"
      subtitle="Adjust dimensions to inspect parameter share, GQA KV-cache reduction, and 6ND FLOPs per token."
    >
      <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ControlSlider
          label="Layers (n_layers)"
          value={layers}
          display={String(layers)}
          min={4}
          max={32}
          step={2}
          onChange={setLayers}
        />
        <ControlSlider
          label="Width (d_model)"
          value={dModel}
          display={`${dModel} (${nHeads} Q heads, d_ff=${dFf})`}
          min={256}
          max={2048}
          step={128}
          onChange={setDModel}
        />
        <ControlSlider
          label="GQA Compression (Q:KV ratio)"
          value={kvRatio}
          display={`${kvRatio}:1 (${nKvHeads} KV heads)`}
          min={1}
          max={4}
          step={1}
          onChange={setKvRatio}
        />
        <ControlSlider
          label="Context Length (seq_len)"
          value={seqLen}
          display={`${seqLen} tokens`}
          min={512}
          max={8192}
          step={512}
          onChange={setSeqLen}
        />
      </div>

      <div className="mb-4 flex items-center justify-between text-[12px]">
        <span className="text-muted-foreground">
          Aspect ratio <code className="font-mono text-foreground">d_model / n_layers</code> ={" "}
          <strong className="font-mono text-foreground">{(dModel / layers).toFixed(0)}</strong>{" "}
          (sweet spot: 64–128)
        </span>
        <label className="flex cursor-pointer items-center gap-2 text-muted-foreground">
          <span>Tie embeddings</span>
          <Switch checked={tied} onCheckedChange={setTied} />
        </label>
      </div>

      {/* Parameter distribution bar */}
      <div className="space-y-1.5">
        <div className="flex h-3 w-full overflow-hidden rounded-full bg-secondary">
          <div style={{ width: `${embPct}%` }} className="bg-warn" title="Embeddings" />
          <div style={{ width: `${attnPct}%` }} className="bg-link" title="Attention" />
          <div style={{ width: `${mlpPct}%` }} className="bg-good" title="SwiGLU MLP" />
        </div>
        <div className="flex flex-wrap gap-4 font-mono text-[11px] text-muted-foreground tabular-nums">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-warn" />
            Emb {(embParams / 1e6).toFixed(1)}M ({embPct.toFixed(0)}%)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-link" />
            Attn {((layers * attnPerLayer) / 1e6).toFixed(1)}M ({attnPct.toFixed(0)}%)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-good" />
            SwiGLU MLP {((layers * mlpPerLayer) / 1e6).toFixed(1)}M ({mlpPct.toFixed(0)}%)
          </span>
        </div>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-3">
        <div className="rounded-lg border border-border bg-card px-3 py-2.5">
          <div className="text-[10.5px] text-muted-foreground">Total Parameters</div>
          <div className="mt-0.5 font-mono text-[16px] font-semibold tabular-nums">
            {(totalParams / 1e6).toFixed(1)}M
          </div>
          <div className="font-mono text-[10.5px] text-muted-foreground">
            BF16 weights: {((totalParams * 2) / 1e6).toFixed(0)} MB
          </div>
        </div>
        <div className="rounded-lg border border-border bg-card px-3 py-2.5">
          <div className="text-[10.5px] text-muted-foreground">KV Cache (B=16, BF16)</div>
          <div className="mt-0.5 font-mono text-[16px] font-semibold tabular-nums">
            {kvCacheMb >= 1024 ? `${(kvCacheMb / 1024).toFixed(2)} GB` : `${kvCacheMb.toFixed(0)} MB`}
          </div>
          <div className="font-mono text-[10.5px] text-good">
            {(mhaKvMb / kvCacheMb).toFixed(1)}× smaller vs MHA
          </div>
        </div>
        <div className="rounded-lg border border-border bg-card px-3 py-2.5">
          <div className="text-[10.5px] text-muted-foreground">Train FLOPs / token</div>
          <div className="mt-0.5 font-mono text-[16px] font-semibold tabular-nums">
            {(flopsPerTok / 1e9).toFixed(2)} GFLOPs
          </div>
          <div className="font-mono text-[10.5px] text-muted-foreground">
            step-0 loss ≈ {Math.log(vocab).toFixed(2)}
          </div>
        </div>
      </div>
    </WidgetShell>
  );
});

const BASE_LOGITS = [1.4, 0.9, -0.3, 0.4, 1.85, 0.1, -0.6, 0.7];

const StabilityLabWidget = memo(function StabilityLabWidget() {
  const [layers, setLayers] = useState(24);
  const [qkScale, setQkScale] = useState(3.2);
  const [useResidScale, setUseResidScale] = useState(true);
  const [useQkNorm, setUseQkNorm] = useState(true);

  const { stdCurve, finalStd, unscaledFinalStd } = useMemo(() => {
    const pts: { layer: number; std: number }[] = [];
    for (let l = 0; l <= layers; l++) {
      const varPerBranch = useResidScale ? 1 / (2 * layers) : 1.0;
      const variance = 1.0 + 2 * l * varPerBranch;
      pts.push({ layer: l, std: Math.sqrt(variance) });
    }
    return {
      stdCurve: pts,
      finalStd: pts[pts.length - 1].std,
      unscaledFinalStd: Math.sqrt(1 + 2 * layers),
    };
  }, [layers, useResidScale]);

  const { probs, maxLogit, entropy } = useMemo(() => {
    // Dot product Q·K scales quadratically with Q/K weight norm unless QK-Norm bounds them
    const effScale = useQkNorm ? 1.0 : qkScale * qkScale;
    const scaled = BASE_LOGITS.map((v) => v * effScale);
    const maxV = Math.max(...scaled);
    const exps = scaled.map((v) => Math.exp(Math.max(-60, v - maxV)));
    const sum = exps.reduce((a, b) => a + b, 0);
    const p = exps.map((e) => e / sum);
    const ent = -p.reduce((acc, v) => (v > 1e-12 ? acc + v * Math.log(v) : acc), 0);
    return { probs: p, maxLogit: maxV, entropy: ent };
  }, [qkScale, useQkNorm]);

  const W = 640;
  const H = 225;
  const maxY = Math.max(4, unscaledFinalStd * 1.08);
  const lx = (l: number) => 38 + (l / layers) * 255;
  const ly = (s: number) => 188 - (Math.min(s, maxY) / maxY) * 145;
  const curvePts = stdCurve.map((p) => `${lx(p.layer).toFixed(1)},${ly(p.std).toFixed(1)}`).join(" ");

  const collapsed = entropy < 0.35;

  return (
    <WidgetShell
      title="Residual variance & QK-Norm stability"
      subtitle="Toggle 1/sqrt(2L) init and QK-Norm as depth and Q/K weight scale grow."
    >
      <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ControlSlider
          label="Depth (n_layers)"
          value={layers}
          display={`${layers} layers (${2 * layers} residual adds)`}
          min={4}
          max={64}
          step={4}
          onChange={setLayers}
        />
        <ControlSlider
          label="Q/K weight growth scale"
          value={qkScale}
          display={`${qkScale.toFixed(1)}×`}
          min={1.0}
          max={5.0}
          step={0.2}
          onChange={setQkScale}
        />
      </div>

      <div className="mb-4 flex flex-wrap items-center gap-x-6 gap-y-2 text-[12px]">
        <label className="flex cursor-pointer items-center gap-2 text-muted-foreground">
          <span>Residual 1/√(2L) init</span>
          <Switch checked={useResidScale} onCheckedChange={setUseResidScale} />
        </label>
        <label className="flex cursor-pointer items-center gap-2 text-muted-foreground">
          <span>QK-Norm</span>
          <Switch checked={useQkNorm} onCheckedChange={setUseQkNorm} />
        </label>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full rounded-lg border border-border bg-card font-mono"
      >
        {/* Left: Residual stream std across depth */}
        <text x={38} y={20} fill="var(--foreground)" fontSize={11}>
          Residual std across layers
        </text>
        <line x1={38} y1={188} x2={295} y2={188} stroke="var(--border)" />
        <line
          x1={38}
          y1={ly(Math.SQRT2)}
          x2={295}
          y2={ly(Math.SQRT2)}
          stroke="var(--border)"
          strokeDasharray="3 3"
        />
        <polyline
          fill="none"
          stroke={useResidScale ? "var(--good)" : "var(--warn)"}
          strokeWidth={2.4}
          points={curvePts}
        />
        <text x={38} y={208} fill="var(--muted-foreground)" fontSize={10}>
          layer 0
        </text>
        <text x={295} y={208} fill="var(--muted-foreground)" fontSize={10} textAnchor="end">
          layer {layers} (std {finalStd.toFixed(2)})
        </text>

        <line x1={325} y1={14} x2={325} y2={212} stroke="var(--border)" />

        {/* Right: Attention softmax weights over 8 tokens */}
        <text x={352} y={20} fill="var(--foreground)" fontSize={11}>
          Attention softmax over 8 tokens
        </text>
        <line x1={352} y1={188} x2={614} y2={188} stroke="var(--border)" />
        {probs.map((p, i) => {
          const barW = 24;
          const x = 358 + i * 32;
          const h = Math.max(2, p * 145);
          return (
            <g key={i}>
              <rect
                x={x}
                y={188 - h}
                width={barW}
                height={h}
                rx={3}
                fill={collapsed ? "var(--destructive)" : "var(--c1)"}
                opacity={0.9}
              />
              <text
                x={x + barW / 2}
                y={205}
                fill="var(--muted-foreground)"
                fontSize={9.5}
                textAnchor="middle"
              >
                t{i}
              </text>
            </g>
          );
        })}
        <text
          x={614}
          y={20}
          fill={collapsed ? "var(--destructive)" : "var(--good)"}
          fontSize={10.5}
          textAnchor="end"
        >
          {collapsed ? "ENTROPY COLLAPSE" : "Bounded"}
        </text>
      </svg>

      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[11.5px] text-muted-foreground tabular-nums">
        <span>
          final std <strong className="text-foreground">{finalStd.toFixed(2)}</strong>
        </span>
        <span>
          max Q·K logit <strong className="text-foreground">{maxLogit.toFixed(1)}</strong>
        </span>
        <span>
          attn entropy{" "}
          <strong className={collapsed ? "text-destructive" : "text-foreground"}>
            {entropy.toFixed(2)}
          </strong>{" "}
          (max {Math.log(BASE_LOGITS.length).toFixed(2)})
        </span>
      </div>
    </WidgetShell>
  );
});

const GQA_KV_CHOICES = [1, 2, 4, 6, 12];

const RopeGqaWidget = memo(function RopeGqaWidget() {
  const [posQ, setPosQ] = useState(7);
  const [posK, setPosK] = useState(4);
  const [kvIdx, setKvIdx] = useState(2); // 4 KV heads (3:1 GQA on 12 Q heads)

  const nHeads = 12;
  const nKvHeads = GQA_KV_CHOICES[kvIdx] ?? 4;
  const ratio = nHeads / nKvHeads;

  // Pair 0 rotates at omega = 0.35 rad/token for clear visual intuition
  const omega = 0.35;
  const angQ = posQ * omega;
  const angK = posK * omega;
  const relDist = posQ - posK;
  const dot = Math.cos(angQ - angK);

  const cx = 155;
  const cy = 114;
  const r = 74;
  const qx = cx + Math.cos(-angQ) * r;
  const qy = cy + Math.sin(-angQ) * r;
  const kx = cx + Math.cos(-angK) * r;
  const ky = cy + Math.sin(-angK) * r;

  const shiftBoth = (delta: number) => {
    const nextQ = Math.max(0, Math.min(24, posQ + delta));
    const nextK = Math.max(0, Math.min(24, posK + delta));
    if (nextQ - nextK === relDist) {
      setPosQ(nextQ);
      setPosK(nextK);
    }
  };

  return (
    <WidgetShell
      title="RoPE relative rotation & GQA head sharing"
      subtitle="Shift both positions together to verify Q·K depends only on (m − n), then slide KV heads."
    >
      <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <ControlSlider
          label="Query position (m)"
          value={posQ}
          display={`token ${posQ}`}
          min={0}
          max={24}
          step={1}
          onChange={setPosQ}
        />
        <ControlSlider
          label="Key position (n)"
          value={posK}
          display={`token ${posK}`}
          min={0}
          max={24}
          step={1}
          onChange={setPosK}
        />
        <ControlSlider
          label="KV heads (12 Q heads)"
          value={kvIdx}
          display={`${nKvHeads} KV (${nKvHeads === 12 ? "MHA 1:1" : nKvHeads === 1 ? "MQA 12:1" : `GQA ${ratio}:1`})`}
          min={0}
          max={GQA_KV_CHOICES.length - 1}
          step={1}
          onChange={setKvIdx}
        />
      </div>

      <div className="mb-3 flex flex-wrap items-center gap-2 text-[12px]">
        <span className="text-muted-foreground">Shift both tokens together:</span>
        <button
          type="button"
          onClick={() => shiftBoth(-3)}
          className="rounded border border-border bg-card px-2 py-0.5 font-mono text-[11.5px] text-foreground transition-colors hover:bg-secondary"
        >
          m−3, n−3
        </button>
        <button
          type="button"
          onClick={() => shiftBoth(3)}
          className="rounded border border-border bg-card px-2 py-0.5 font-mono text-[11.5px] text-foreground transition-colors hover:bg-secondary"
        >
          m+3, n+3
        </button>
        <span className="font-mono text-[11.5px] text-muted-foreground">
          (m − n = <strong className="text-foreground">{relDist}</strong> stays fixed → dot product stays{" "}
          <strong className="text-good">{dot.toFixed(3)}</strong>)
        </span>
      </div>

      <svg
        viewBox="0 0 640 225"
        className="w-full rounded-lg border border-border bg-card font-mono"
      >
        {/* Left: RoPE 2D rotation plane */}
        <text x={20} y={20} fill="var(--foreground)" fontSize={11}>
          RoPE 2D pair (angle = pos · ω)
        </text>
        <circle cx={cx} cy={cy} r={r} fill="none" stroke="var(--border)" strokeDasharray="3 3" />
        <line x1={cx - r - 10} y1={cy} x2={cx + r + 10} y2={cy} stroke="var(--border)" />
        <line x1={cx} y1={cy - r - 10} x2={cx} y2={cy + r + 10} stroke="var(--border)" />

        <line x1={cx} y1={cy} x2={qx} y2={qy} stroke="var(--c1)" strokeWidth={2.5} />
        <circle cx={qx} cy={qy} r={4.5} fill="var(--c1)" />
        <text x={qx + (qx >= cx ? 8 : -28)} y={qy + 4} fill="var(--c1)" fontSize={10.5}>
          Q(m={posQ})
        </text>

        <line x1={cx} y1={cy} x2={kx} y2={ky} stroke="var(--good)" strokeWidth={2.5} />
        <circle cx={kx} cy={ky} r={4.5} fill="var(--good)" />
        <text x={kx + (kx >= cx ? 8 : -28)} y={ky + 4} fill="var(--good)" fontSize={10.5}>
          K(n={posK})
        </text>

        <text x={cx} y={212} fill="var(--muted-foreground)" fontSize={10.5} textAnchor="middle">
          Q · K = cos(({relDist}) · ω) = {dot.toFixed(3)}
        </text>

        <line x1={312} y1={14} x2={312} y2={212} stroke="var(--border)" />

        {/* Right: GQA 12 Q heads -> nKvHeads KV heads */}
        <text x={334} y={20} fill="var(--foreground)" fontSize={11}>
          GQA routing (12 Q → {nKvHeads} KV heads)
        </text>
        {Array.from({ length: nHeads }, (_, q) => {
          const kv = Math.floor(q / ratio);
          const qxPos = 342 + q * 24;
          const kvSpan = 264;
          const kvxPos =
            nKvHeads === 1
              ? 342 + kvSpan / 2
              : 342 + (kv / (nKvHeads - 1)) * kvSpan;
          return (
            <g key={q}>
              <line
                x1={qxPos}
                y1={64}
                x2={kvxPos}
                y2={150}
                stroke="var(--border)"
                strokeWidth={1.3}
              />
              <rect
                x={qxPos - 8}
                y={46}
                width={16}
                height={18}
                rx={3}
                fill="var(--secondary)"
                stroke="var(--c1)"
                strokeWidth={1.2}
              />
              <text x={qxPos} y={58} fill="var(--foreground)" fontSize={8.5} textAnchor="middle">
                {q}
              </text>
            </g>
          );
        })}
        {Array.from({ length: nKvHeads }, (_, kv) => {
          const kvSpan = 264;
          const kvxPos =
            nKvHeads === 1
              ? 342 + kvSpan / 2
              : 342 + (kv / (nKvHeads - 1)) * kvSpan;
          return (
            <g key={kv}>
              <rect
                x={kvxPos - 10}
                y={150}
                width={20}
                height={20}
                rx={4}
                fill="var(--good)"
                opacity={0.9}
              />
              <text x={kvxPos} y={163} fill="var(--background)" fontSize={9} textAnchor="middle">
                K{kv}
              </text>
            </g>
          );
        })}
        <text x={474} y={208} fill="var(--muted-foreground)" fontSize={10.5} textAnchor="middle">
          KV cache is {ratio}× smaller than MHA ({nKvHeads === 12 ? "100%" : `${Math.round((100 / ratio))}%`} of MHA memory)
        </text>
      </svg>
    </WidgetShell>
  );
});

const SAMPLE_TOKENS = [
  { word: "attention", logit: 4.8 },
  { word: "layers", logit: 4.1 },
  { word: "weights", logit: 3.4 },
  { word: "tokens", logit: 2.5 },
  { word: "caching", logit: 1.6 },
  { word: "bananas", logit: -0.4 },
];

const KvSamplingWidget = memo(function KvSamplingWidget() {
  const [promptLen, setPromptLen] = useState(256);
  const [genTokens, setGenTokens] = useState(128);
  const [temp, setTemp] = useState(0.8);
  const [topP, setTopP] = useState(0.9);

  // Relative forward token-passes: cached processes P + G tokens; naive recomputes P + (P+1) + ... + (P+G-1)
  const cachedPasses = promptLen + genTokens;
  const naivePasses = (genTokens * (2 * promptLen + genTokens - 1)) / 2;
  const workRatio = naivePasses / Math.max(1, cachedPasses);

  const sampling = useMemo(() => {
    const rawProbs = (() => {
      if (temp <= 0.01) {
        return SAMPLE_TOKENS.map((_, i) => (i === 0 ? 1 : 0));
      }
      const scaled = SAMPLE_TOKENS.map((t) => t.logit / temp);
      const maxL = Math.max(...scaled);
      const exps = scaled.map((v) => Math.exp(v - maxL));
      const sum = exps.reduce((a, b) => a + b, 0);
      return exps.map((e) => e / sum);
    })();

    // Exact lab/model.py top-p logic: mask = (cum_probs - sorted_probs) > top_p
    let cum = 0;
    const keptFlags = rawProbs.map((p) => {
      cum += p;
      return cum - p <= topP;
    });
    const keptSum = rawProbs.reduce((acc, p, i) => (keptFlags[i] ? acc + p : acc), 0);
    const finalProbs = rawProbs.map((p, i) => (keptFlags[i] && keptSum > 0 ? p / keptSum : 0));

    return SAMPLE_TOKENS.map((t, i) => ({
      word: t.word,
      raw: rawProbs[i],
      final: finalProbs[i],
      kept: keptFlags[i],
    }));
  }, [temp, topP]);

  // Build cumulative token-work curve across decode steps 1..genTokens
  const curvePts = useMemo(() => {
    const nPts = 24;
    const maxWork = Math.max(1, naivePasses);
    const cached: string[] = [];
    const naive: string[] = [];
    for (let i = 0; i <= nPts; i++) {
      const g = Math.round((i / nPts) * genTokens);
      const x = 36 + (i / nPts) * 244;
      const cWork = promptLen + g;
      const nWork = g === 0 ? promptLen : (g * (2 * promptLen + g - 1)) / 2;
      const cy = 186 - (cWork / maxWork) * 144;
      const ny = 186 - (nWork / maxWork) * 144;
      cached.push(`${x.toFixed(1)},${cy.toFixed(1)}`);
      naive.push(`${x.toFixed(1)},${ny.toFixed(1)}`);
    }
    return { cached: cached.join(" "), naive: naive.join(" ") };
  }, [promptLen, genTokens, naivePasses]);

  const keptCount = sampling.filter((s) => s.kept).length;

  return (
    <WidgetShell
      title="KV-cache work savings & temperature / top-p sampling"
      subtitle="See how KVCache cuts quadratic recomputation and how temperature + top-p reshape next-token probabilities."
    >
      <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ControlSlider
          label="Prompt length (prefill)"
          value={promptLen}
          display={`${promptLen} tokens`}
          min={32}
          max={1024}
          step={32}
          onChange={setPromptLen}
        />
        <ControlSlider
          label="Generated tokens (decode)"
          value={genTokens}
          display={`${genTokens} tokens`}
          min={16}
          max={512}
          step={16}
          onChange={setGenTokens}
        />
        <ControlSlider
          label="Temperature"
          value={temp}
          display={temp <= 0.01 ? "0.00 (greedy)" : temp.toFixed(2)}
          min={0.0}
          max={1.8}
          step={0.05}
          onChange={setTemp}
        />
        <ControlSlider
          label="Top-p (nucleus)"
          value={topP}
          display={topP.toFixed(2)}
          min={0.1}
          max={1.0}
          step={0.05}
          onChange={setTopP}
        />
      </div>

      <svg
        viewBox="0 0 640 225"
        className="w-full rounded-lg border border-border bg-card font-mono"
      >
        {/* Left: Cumulative token forward passes (Cached vs Uncached) */}
        <text x={36} y={20} fill="var(--foreground)" fontSize={11}>
          Total token passes (naive vs KVCache)
        </text>
        <line x1={36} y1={186} x2={284} y2={186} stroke="var(--border)" />
        <polyline fill="none" stroke="var(--warn)" strokeWidth={2.2} points={curvePts.naive} />
        <polyline fill="none" stroke="var(--good)" strokeWidth={2.4} points={curvePts.cached} />
        <text x={282} y={48} fill="var(--warn)" fontSize={10} textAnchor="end">
          No cache: {(naivePasses / 1000).toFixed(1)}k
        </text>
        <text x={282} y={176} fill="var(--good)" fontSize={10} textAnchor="end">
          KVCache: {cachedPasses.toLocaleString()}
        </text>
        <text x={36} y={206} fill="var(--muted-foreground)" fontSize={10}>
          token 1
        </text>
        <text x={284} y={206} fill="var(--muted-foreground)" fontSize={10} textAnchor="end">
          token {genTokens} ({workRatio.toFixed(1)}× less work)
        </text>

        <line x1={314} y1={14} x2={314} y2={212} stroke="var(--border)" />

        {/* Right: Temperature + Top-p token probability bars */}
        <text x={338} y={20} fill="var(--foreground)" fontSize={11}>
          Next-token probabilities ({keptCount}/{sampling.length} kept)
        </text>
        {sampling.map((item, i) => {
          const y = 38 + i * 28;
          const barMax = 165;
          const barW = Math.max(2, item.final * barMax);
          return (
            <g key={item.word} opacity={item.kept ? 1 : 0.32}>
              <text x={338} y={y + 13} fill="var(--foreground)" fontSize={10.5}>
                {item.word}
              </text>
              <rect x={412} y={y + 2} width={barMax} height={14} rx={3} fill="var(--secondary)" />
              <rect
                x={412}
                y={y + 2}
                width={barW}
                height={14}
                rx={3}
                fill={item.kept ? "var(--c1)" : "var(--muted-foreground)"}
              />
              <text x={616} y={y + 13} fill="var(--muted-foreground)" fontSize={10} textAnchor="end">
                {item.kept ? `${(item.final * 100).toFixed(1)}%` : "pruned"}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[11.5px] text-muted-foreground tabular-nums">
        <span>
          KVCache savings <strong className="text-good">{workRatio.toFixed(1)}×</strong> fewer token passes
        </span>
        <span>
          active nucleus <strong className="text-foreground">{keptCount}</strong> token{keptCount === 1 ? "" : "s"}
        </span>
      </div>
    </WidgetShell>
  );
});

const TrainingStepLabWidget = memo(function TrainingStepLabWidget() {
  const [paramsM, setParamsM] = useState(114);
  const [microBatch, setMicroBatch] = useState(16);
  const [gradAccum, setGradAccum] = useState(4);
  const [seqLen, setSeqLen] = useState(1024);

  const weightsGb = (paramsM * 1e6 * 4) / 1e9;
  const gradsGb = (paramsM * 1e6 * 4) / 1e9;
  const optimGb = (paramsM * 1e6 * 8) / 1e9;
  // Empirical activation footprint matching our 114M (12L, d=768, B=16, T=1024 -> ~10 GB)
  const scaleFactor = Math.sqrt(paramsM / 114);
  const actGb = 10.0 * (microBatch / 16) * (seqLen / 1024) * scaleFactor;
  const totalGb = weightsGb + gradsGb + optimGb + actGb;
  const batchTokens = microBatch * gradAccum * seqLen;

  const wPct = (weightsGb / totalGb) * 100;
  const gPct = (gradsGb / totalGb) * 100;
  const oPct = (optimGb / totalGb) * 100;
  const aPct = (actGb / totalGb) * 100;

  return (
    <WidgetShell
      title="Training VRAM & gradient accumulation budget"
      subtitle="Halve micro-batch and double grad_accum to keep batch tokens identical while cutting activation VRAM in half."
    >
      <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ControlSlider
          label="Model size (parameters)"
          value={paramsM}
          display={`${paramsM}M`}
          min={25}
          max={500}
          step={25}
          onChange={setParamsM}
        />
        <ControlSlider
          label="Micro-batch size"
          value={microBatch}
          display={`${microBatch} seqs`}
          min={2}
          max={32}
          step={2}
          onChange={setMicroBatch}
        />
        <ControlSlider
          label="Gradient accumulation steps"
          value={gradAccum}
          display={`${gradAccum}×`}
          min={1}
          max={16}
          step={1}
          onChange={setGradAccum}
        />
        <ControlSlider
          label="Context length (seq_len)"
          value={seqLen}
          display={`${seqLen} tokens`}
          min={256}
          max={2048}
          step={256}
          onChange={setSeqLen}
        />
      </div>

      <div className="space-y-1.5">
        <div className="flex h-3.5 w-full overflow-hidden rounded-full bg-secondary">
          <div style={{ width: `${wPct}%` }} className="bg-link" title="Master weights (FP32)" />
          <div style={{ width: `${gPct}%` }} className="bg-warn" title="Gradients" />
          <div style={{ width: `${oPct}%` }} className="bg-c4" title="AdamW states (m, v)" />
          <div style={{ width: `${aPct}%` }} className="bg-good" title="Forward activations" />
        </div>
        <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-muted-foreground tabular-nums">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-link" />
            Weights {weightsGb.toFixed(2)} GB
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-warn" />
            Grads {gradsGb.toFixed(2)} GB
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-c4" />
            AdamW m+v {optimGb.toFixed(2)} GB
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-good" />
            Activations {actGb.toFixed(2)} GB ({aPct.toFixed(0)}%)
          </span>
        </div>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-3">
        <div className="rounded-lg border border-border bg-card px-3 py-2.5">
          <div className="text-[10.5px] text-muted-foreground">Estimated Peak VRAM</div>
          <div className="mt-0.5 font-mono text-[16px] font-semibold tabular-nums">
            {totalGb.toFixed(1)} GB
          </div>
          <div className="font-mono text-[10.5px] text-muted-foreground">
            static {(weightsGb + gradsGb + optimGb).toFixed(1)} GB + act {actGb.toFixed(1)} GB
          </div>
        </div>
        <div className="rounded-lg border border-border bg-card px-3 py-2.5">
          <div className="text-[10.5px] text-muted-foreground">Effective Batch / Step</div>
          <div className="mt-0.5 font-mono text-[16px] font-semibold tabular-nums">
            {batchTokens.toLocaleString()}
          </div>
          <div className="font-mono text-[10.5px] text-muted-foreground">
            {microBatch} × {gradAccum} × {seqLen} tokens
          </div>
        </div>
        <div className="rounded-lg border border-border bg-card px-3 py-2.5">
          <div className="text-[10.5px] text-muted-foreground">Loss Scale Factor</div>
          <div className="mt-0.5 font-mono text-[16px] font-semibold tabular-nums">
            1 / {gradAccum}
          </div>
          <div className="font-mono text-[10.5px] text-muted-foreground">
            per micro-batch backward
          </div>
        </div>
      </div>
    </WidgetShell>
  );
});

const RAW_SINGULAR_VALS = [1.0, 0.42, 0.24, 0.14, 0.08, 0.04];

function newtonSchulzScalar(s: number, steps: number): number {
  let x = s;
  for (let i = 0; i < steps; i++) {
    const x2 = x * x;
    x = 3.4445 * x - 4.775 * x * x2 + 2.0315 * x * x2 * x2;
  }
  return Math.max(0, Math.min(1.4, x));
}

const LrScheduleLabWidget = memo(function LrScheduleLabWidget() {
  const [totalSteps, setTotalSteps] = useState(1000);
  const [warmupSteps, setWarmupSteps] = useState(100);
  const [nsSteps, setNsSteps] = useState(5);

  const { wsdPts, cosPts } = useMemo(() => {
    const n = 80;
    const wsd: string[] = [];
    const cos: string[] = [];
    const decaySteps = Math.max(1, Math.floor(0.2 * totalSteps));
    const stableEnd = totalSteps - decaySteps;

    for (let i = 0; i <= n; i++) {
      const step = Math.round((i / n) * totalSteps);
      const x = 36 + (i / n) * 250;

      const wMult =
        step < warmupSteps
          ? (step + 1) / Math.max(1, warmupSteps)
          : step < stableEnd
            ? 1.0
            : Math.max(0.05, 1.0 - 0.95 * ((step - stableEnd) / decaySteps));

      const cMult =
        step < warmupSteps
          ? (step + 1) / Math.max(1, warmupSteps)
          : 0.1 + 0.45 * (1 + Math.cos(Math.PI * Math.min(1, (step - warmupSteps) / Math.max(1, totalSteps - warmupSteps))));

      wsd.push(`${x.toFixed(1)},${(186 - wMult * 144).toFixed(1)}`);
      cos.push(`${x.toFixed(1)},${(186 - cMult * 144).toFixed(1)}`);
    }
    return { wsdPts: wsd.join(" "), cosPts: cos.join(" ") };
  }, [totalSteps, warmupSteps]);

  const nsVals = useMemo(
    () => RAW_SINGULAR_VALS.map((s) => newtonSchulzScalar(s, nsSteps)),
    [nsSteps],
  );

  return (
    <WidgetShell
      title="WSD vs Cosine schedule & Muon Newton-Schulz orthogonalization"
      subtitle="Compare WSD's flat plateau against Cosine decay, and step Newton-Schulz iterations from 0 to 5."
    >
      <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <ControlSlider
          label="Total steps"
          value={totalSteps}
          display={String(totalSteps)}
          min={200}
          max={3000}
          step={100}
          onChange={setTotalSteps}
        />
        <ControlSlider
          label="Warmup steps"
          value={warmupSteps}
          display={String(warmupSteps)}
          min={10}
          max={300}
          step={10}
          onChange={setWarmupSteps}
        />
        <ControlSlider
          label="Muon Newton-Schulz steps"
          value={nsSteps}
          display={`${nsSteps} ${nsSteps === 0 ? "(raw grad)" : "iters"}`}
          min={0}
          max={5}
          step={1}
          onChange={setNsSteps}
        />
      </div>

      <svg
        viewBox="0 0 640 225"
        className="w-full rounded-lg border border-border bg-card font-mono"
      >
        {/* Left: WSD vs Cosine LR multiplier */}
        <text x={36} y={20} fill="var(--foreground)" fontSize={11}>
          LR multiplier: WSD (green) vs Cosine (blue)
        </text>
        <line x1={36} y1={186} x2={286} y2={186} stroke="var(--border)" />
        <line x1={36} y1={42} x2={286} y2={42} stroke="var(--border)" strokeDasharray="3 3" />
        <polyline fill="none" stroke="var(--c1)" strokeWidth={2.2} strokeDasharray="5 3" points={cosPts} />
        <polyline fill="none" stroke="var(--good)" strokeWidth={2.4} points={wsdPts} />
        <text x={36} y={206} fill="var(--muted-foreground)" fontSize={10}>
          step 0
        </text>
        <text x={286} y={206} fill="var(--muted-foreground)" fontSize={10} textAnchor="end">
          step {totalSteps}
        </text>

        <line x1={318} y1={14} x2={318} y2={212} stroke="var(--border)" />

        {/* Right: Singular values before/after Newton-Schulz */}
        <text x={346} y={20} fill="var(--foreground)" fontSize={11}>
          Update singular values (ns_steps = {nsSteps})
        </text>
        <line x1={346} y1={186} x2={614} y2={186} stroke="var(--border)" />
        <line x1={346} y1={66} x2={614} y2={66} stroke="var(--border)" strokeDasharray="3 3" />
        <text x={614} y={62} fill="var(--muted-foreground)" fontSize={9.5} textAnchor="end">
          target ≈ 1.0
        </text>
        {nsVals.map((v, i) => {
          const barW = 30;
          const x = 356 + i * 42;
          const h = Math.max(3, (v / 1.2) * 144);
          return (
            <g key={i}>
              <rect
                x={x}
                y={186 - h}
                width={barW}
                height={h}
                rx={3}
                fill={nsSteps === 0 ? "var(--warn)" : "var(--good)"}
                opacity={0.9}
              />
              <text x={x + barW / 2} y={204} fill="var(--muted-foreground)" fontSize={9.5} textAnchor="middle">
                σ{i + 1}
              </text>
              <text x={x + barW / 2} y={180 - h} fill="var(--foreground)" fontSize={9} textAnchor="middle">
                {v.toFixed(2)}
              </text>
            </g>
          );
        })}
      </svg>
    </WidgetShell>
  );
});

const MoeRouterWidget = memo(function MoeRouterWidget() {
  const [nExperts, setNExperts] = useState(8);
  const [topK, setTopK] = useState(2);
  const [auxOn, setAuxOn] = useState(true);

  const safeK = Math.min(topK, nExperts);
  // Based on our 114M small preset (38.6M emb, 18.9M attn, 56.6M dense MLP)
  const baseNonMlpM = 38.63 + 18.88;
  const activeMlpM = 56.62; // matched active FLOPs: each expert has d_ff / top_k
  const totalMlpM = activeMlpM * (nExperts / safeK);
  const activeTotalM = baseNonMlpM + activeMlpM;
  const totalParamsM = baseNonMlpM + totalMlpM;

  // Simulated expert traffic fractions f_i (balanced vs collapsed routing)
  const { loads, auxLoss } = useMemo(() => {
    const raw = Array.from({ length: nExperts }, (_, i) => {
      if (auxOn) {
        return 1.0 + 0.12 * Math.sin(i * 1.9 + 0.4);
      }
      // Without load balancing, 1-2 experts capture most traffic while others starve
      return i === 1 ? 6.5 : i === 4 ? 2.4 : 0.12;
    });
    const sum = raw.reduce((a, b) => a + b, 0);
    const f = raw.map((v) => v / sum);
    const aux = nExperts * f.reduce((acc, fi) => acc + fi * fi, 0);
    return { loads: f, auxLoss: aux };
  }, [nExperts, auxOn]);

  const uniform = 1 / nExperts;
  const maxLoad = Math.max(...loads);
  const collapsed = !auxOn;

  return (
    <WidgetShell
      title="Sparse MoE capacity & expert load balancing"
      subtitle="See how MoE grows total parameters at constant active FLOPs, and toggle auxiliary loss to watch expert collapse."
    >
      <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ControlSlider
          label="Total experts (n_experts)"
          value={nExperts}
          display={`${nExperts} experts`}
          min={4}
          max={16}
          step={4}
          onChange={setNExperts}
        />
        <ControlSlider
          label="Active experts / token (top_k)"
          value={safeK}
          display={`top-${safeK} (${Math.round((safeK / nExperts) * 100)}% active)`}
          min={1}
          max={4}
          step={1}
          onChange={setTopK}
        />
      </div>

      <div className="mb-4 flex flex-wrap items-center justify-between gap-2 text-[12px]">
        <span className="font-mono text-muted-foreground tabular-nums">
          Total <strong className="text-foreground">{totalParamsM.toFixed(0)}M</strong> · Active{" "}
          <strong className="text-good">{activeTotalM.toFixed(0)}M</strong> (
          {(totalParamsM / activeTotalM).toFixed(1)}× capacity at same FLOPs/token)
        </span>
        <label className="flex cursor-pointer items-center gap-2 text-muted-foreground">
          <span>Load-balance aux loss</span>
          <Switch checked={auxOn} onCheckedChange={setAuxOn} />
        </label>
      </div>

      <svg
        viewBox="0 0 640 210"
        className="w-full rounded-lg border border-border bg-card font-mono"
      >
        <text x={24} y={20} fill="var(--foreground)" fontSize={11}>
          Token share routed to each expert (dashed = ideal uniform {(uniform * 100).toFixed(1)}%)
        </text>
        <line x1={24} y1={176} x2={616} y2={176} stroke="var(--border)" />
        <line
          x1={24}
          y1={176 - Math.min(1, uniform / 0.7) * 132}
          x2={616}
          y2={176 - Math.min(1, uniform / 0.7) * 132}
          stroke="var(--border)"
          strokeDasharray="4 3"
        />
        {loads.map((f, i) => {
          const slotW = 584 / nExperts;
          const barW = Math.max(12, Math.min(34, slotW - 10));
          const x = 28 + i * slotW + (slotW - barW) / 2;
          const h = Math.max(3, Math.min(1, f / 0.7) * 132);
          const hot = f > uniform * 2.2;
          const dead = f < uniform * 0.3;
          return (
            <g key={i}>
              <rect
                x={x}
                y={176 - h}
                width={barW}
                height={h}
                rx={3}
                fill={hot ? "var(--destructive)" : dead ? "var(--muted-foreground)" : "var(--good)"}
                opacity={dead ? 0.35 : 0.9}
              />
              <text
                x={x + barW / 2}
                y={193}
                fill="var(--muted-foreground)"
                fontSize={9}
                textAnchor="middle"
              >
                E{i}
              </text>
              {nExperts <= 8 && (
                <text
                  x={x + barW / 2}
                  y={170 - h}
                  fill="var(--foreground)"
                  fontSize={9}
                  textAnchor="middle"
                >
                  {(f * 100).toFixed(0)}%
                </text>
              )}
            </g>
          );
        })}
        <text
          x={616}
          y={20}
          fill={collapsed ? "var(--destructive)" : "var(--good)"}
          fontSize={10.5}
          textAnchor="end"
        >
          {collapsed ? "EXPERT COLLAPSE" : "Balanced"}
        </text>
      </svg>

      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[11.5px] text-muted-foreground tabular-nums">
        <span>
          aux_loss <strong className={collapsed ? "text-destructive" : "text-foreground"}>{auxLoss.toFixed(2)}</strong>{" "}
          (ideal 1.00)
        </span>
        <span>
          busiest expert <strong className={collapsed ? "text-destructive" : "text-foreground"}>{(maxLoad * 100).toFixed(1)}%</strong>
        </span>
      </div>
    </WidgetShell>
  );
});

const MlaCacheWidget = memo(function MlaCacheWidget() {
  const [seqLen, setSeqLen] = useState(4096);
  const [loraRank, setLoraRank] = useState(128);
  const [batchSize, setBatchSize] = useState(16);

  // Small preset: 12 layers, 12 Q heads, 4 GQA KV heads, head_dim=64, rope_head_dim=32, BF16 (2 bytes)
  const layers = 12;
  const nHeads = 12;
  const nKvHeads = 4;
  const headDim = 64;
  const ropeDim = 32;

  const toMb = (floatsPerTokPerLayer: number) =>
    (layers * batchSize * seqLen * floatsPerTokPerLayer * 2) / 1e6;

  const mhaMb = toMb(2 * nHeads * headDim); // 1536 floats/tok/layer
  const gqaMb = toMb(2 * nKvHeads * headDim); // 512 floats/tok/layer
  const mlaMb = toMb(loraRank + ropeDim); // e.g. 128 + 32 = 160 floats/tok/layer

  const fmtMem = (mb: number) => (mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${mb.toFixed(0)} MB`);

  const rows = [
    { label: "MHA (12 KV)", mb: mhaMb, color: "var(--warn)" },
    { label: "GQA (4 KV)", mb: gqaMb, color: "var(--c1)" },
    { label: `MLA (r=${loraRank}+${ropeDim})`, mb: mlaMb, color: "var(--good)" },
  ];

  return (
    <WidgetShell
      title="MLA vs GQA vs MHA KV-cache footprint"
      subtitle="Slide context length and latent rank to compare BF16 cache size (12 layers, 12 Q heads, head_dim=64)."
    >
      <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <ControlSlider
          label="Context length (seq_len)"
          value={seqLen}
          display={`${seqLen.toLocaleString()} tok`}
          min={1024}
          max={32768}
          step={1024}
          onChange={setSeqLen}
        />
        <ControlSlider
          label="MLA latent rank (kv_lora_rank)"
          value={loraRank}
          display={`${loraRank} (+${ropeDim} RoPE)`}
          min={32}
          max={256}
          step={32}
          onChange={setLoraRank}
        />
        <ControlSlider
          label="Concurrent requests (batch)"
          value={batchSize}
          display={`B = ${batchSize}`}
          min={1}
          max={32}
          step={1}
          onChange={setBatchSize}
        />
      </div>

      <svg
        viewBox="0 0 640 165"
        className="w-full rounded-lg border border-border bg-card font-mono"
      >
        {rows.map((row, i) => {
          const y = 26 + i * 44;
          const barMax = 355;
          const barW = Math.max(4, (row.mb / mhaMb) * barMax);
          return (
            <g key={row.label}>
              <text x={20} y={y + 16} fill="var(--foreground)" fontSize={11}>
                {row.label}
              </text>
              <rect x={165} y={y + 2} width={barMax} height={20} rx={4} fill="var(--secondary)" />
              <rect x={165} y={y + 2} width={barW} height={20} rx={4} fill={row.color} opacity={0.9} />
              <text x={618} y={y + 16} fill="var(--foreground)" fontSize={11} textAnchor="end">
                {fmtMem(row.mb)}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[11.5px] text-muted-foreground tabular-nums">
        <span>
          MLA vs GQA <strong className="text-good">{(gqaMb / mlaMb).toFixed(1)}× smaller</strong>
        </span>
        <span>
          MLA vs MHA <strong className="text-good">{(mhaMb / mlaMb).toFixed(1)}× smaller</strong>
        </span>
        <span>
          cached width <strong className="text-foreground">{loraRank + ropeDim}</strong> floats/tok/layer
        </span>
      </div>
    </WidgetShell>
  );
});

const PpoClipLabWidget = memo(function PpoClipLabWidget() {
  const [adv, setAdv] = useState(1.2);
  const [eps, setEps] = useState(0.2);
  const [ratio, setRatio] = useState(1.35);
  const [lam, setLam] = useState(0.95);

  const rMin = 0.2;
  const rMax = 2.0;
  const clipLo = 1 - eps;
  const clipHi = 1 + eps;

  const evalObj = (r: number) => {
    const unclipped = r * adv;
    const clipped = Math.max(clipLo, Math.min(clipHi, r)) * adv;
    return { unclipped, ppo: Math.min(unclipped, clipped) };
  };

  const cur = evalObj(ratio);
  const isClipped = (adv > 0 && ratio > clipHi) || (adv < 0 && ratio < clipLo);

  const { unclippedPts, ppoPts, sy } = useMemo(() => {
    const maxAbs = Math.max(1.5, Math.abs(adv) * rMax);
    const sx = (r: number) => 36 + ((r - rMin) / (rMax - rMin)) * 248;
    const mapY = (v: number) => 114 - (v / maxAbs) * 72;
    const u: string[] = [];
    const p: string[] = [];
    for (let i = 0; i <= 72; i++) {
      const r = rMin + (i / 72) * (rMax - rMin);
      const val = evalObj(r);
      u.push(`${sx(r).toFixed(1)},${mapY(val.unclipped).toFixed(1)}`);
      p.push(`${sx(r).toFixed(1)},${mapY(val.ppo).toFixed(1)}`);
    }
    return { unclippedPts: u.join(" "), ppoPts: p.join(" "), sy: mapY };
  }, [adv, eps]);

  const sx = (r: number) => 36 + ((r - rMin) / (rMax - rMin)) * 248;

  // GAE credit propagation backwards from a single +1.0 surprise at step t=5
  const gaeWeights = useMemo(() => {
    const gamma = 0.99;
    return Array.from({ length: 6 }, (_, t) => (gamma * lam) ** (5 - t));
  }, [lam]);

  return (
    <WidgetShell
      title="PPO clipped objective & GAE credit assignment"
      subtitle="Drag ratio r past 1±ε to watch PPO flatten the slope to zero, and slide GAE λ to see how far reward propagates backward."
    >
      <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ControlSlider
          label="Advantage (A)"
          value={adv}
          display={`${adv >= 0 ? "+" : ""}${adv.toFixed(1)} (${adv > 0 ? "good action" : adv < 0 ? "bad action" : "neutral"})`}
          min={-2.0}
          max={2.0}
          step={0.2}
          onChange={setAdv}
        />
        <ControlSlider
          label="Policy ratio r = π_new / π_old"
          value={ratio}
          display={ratio.toFixed(2)}
          min={0.2}
          max={2.0}
          step={0.05}
          onChange={setRatio}
        />
        <ControlSlider
          label="Clip epsilon (ε)"
          value={eps}
          display={`±${eps.toFixed(2)} ([${clipLo.toFixed(2)}, ${clipHi.toFixed(2)}])`}
          min={0.05}
          max={0.45}
          step={0.05}
          onChange={setEps}
        />
        <ControlSlider
          label="GAE lambda (λ)"
          value={lam}
          display={`${lam.toFixed(2)} (${lam === 0 ? "1-step TD" : lam === 1 ? "full Monte Carlo" : "balanced"})`}
          min={0.0}
          max={1.0}
          step={0.05}
          onChange={setLam}
        />
      </div>

      <svg
        viewBox="0 0 640 225"
        className="w-full rounded-lg border border-border bg-card font-mono"
      >
        {/* Left: PPO clipped surrogate L_CLIP(r) */}
        <text x={36} y={20} fill="var(--foreground)" fontSize={11}>
          PPO objective L_CLIP(r)
        </text>
        <rect
          x={sx(clipLo)}
          y={34}
          width={Math.max(2, sx(clipHi) - sx(clipLo))}
          height={154}
          fill="var(--good)"
          opacity={0.08}
        />
        <line x1={36} y1={114} x2={284} y2={114} stroke="var(--border)" />
        <line x1={sx(1.0)} y1={34} x2={sx(1.0)} y2={188} stroke="var(--border)" strokeDasharray="3 3" />
        <polyline fill="none" stroke="var(--muted-foreground)" strokeWidth={1.6} strokeDasharray="4 3" opacity={0.55} points={unclippedPts} />
        <polyline fill="none" stroke="var(--good)" strokeWidth={2.5} points={ppoPts} />
        <circle
          cx={sx(ratio)}
          cy={sy(cur.ppo)}
          r={5.5}
          fill={isClipped ? "var(--warn)" : "var(--good)"}
          stroke="var(--card)"
          strokeWidth={1.5}
        />
        <text x={284} y={20} fill={isClipped ? "var(--warn)" : "var(--good)"} fontSize={10} textAnchor="end">
          {isClipped ? "CLIPPED (grad = 0)" : "Active grad"}
        </text>
        <text x={36} y={208} fill="var(--muted-foreground)" fontSize={10}>
          r = 0.2
        </text>
        <text x={sx(1.0)} y={208} fill="var(--muted-foreground)" fontSize={10} textAnchor="middle">
          r = 1.0
        </text>
        <text x={284} y={208} fill="var(--muted-foreground)" fontSize={10} textAnchor="end">
          r = 2.0
        </text>

        <line x1={314} y1={14} x2={314} y2={212} stroke="var(--border)" />

        {/* Right: GAE credit propagation backward from step t=5 */}
        <text x={342} y={20} fill="var(--foreground)" fontSize={11}>
          GAE credit from step t=5 reward
        </text>
        <line x1={342} y1={186} x2={614} y2={186} stroke="var(--border)" />
        {gaeWeights.map((w, i) => {
          const barW = 30;
          const x = 352 + i * 44;
          const h = Math.max(2, w * 138);
          return (
            <g key={i}>
              <rect x={x} y={186 - h} width={barW} height={h} rx={3} fill="var(--c1)" opacity={0.9} />
              <text x={x + barW / 2} y={204} fill="var(--muted-foreground)" fontSize={9.5} textAnchor="middle">
                t={i}
              </text>
              <text x={x + barW / 2} y={180 - h} fill="var(--foreground)" fontSize={9} textAnchor="middle">
                {w.toFixed(2)}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[11.5px] text-muted-foreground tabular-nums">
        <span>
          unclipped r·A = <strong className="text-foreground">{cur.unclipped.toFixed(2)}</strong>
        </span>
        <span>
          L_CLIP = <strong className="text-foreground">{cur.ppo.toFixed(2)}</strong>
        </span>
        <span>
          gradient{" "}
          <strong className={isClipped ? "text-warn" : "text-good"}>
            {isClipped ? "0.00 (clamped)" : `${adv >= 0 ? "+" : ""}${adv.toFixed(2)}`}
          </strong>
        </span>
      </div>
    </WidgetShell>
  );
});

const SftMaskLabWidget = memo(function SftMaskLabWidget() {
  const [maskNonAssistant, setMaskNonAssistant] = useState(true);

  const turns = useMemo(
    () => [
      { role: "system", text: "You are a terse lab assistant. Call tools when needed.", tokens: 12 },
      { role: "user", text: "Compute 42 * 17 using calc.", tokens: 8 },
      { role: "assistant", text: "CALL calc(42*17)", tokens: 6 },
      {
        role: "tool",
        text: '{"id":"req_4821","status":"ok","latency_ms":14,"expr":"42*17","result":714}',
        tokens: 24,
      },
      { role: "assistant", text: "Answer: 714", tokens: 4 },
    ],
    [],
  );

  const totalTokens = turns.reduce((s, t) => s + t.tokens, 0);
  const assistantTokens = turns
    .filter((t) => t.role === "assistant")
    .reduce((s, t) => s + t.tokens, 0);
  const activeTokens = maskNonAssistant ? assistantTokens : totalTokens;
  const assistantShare = (assistantTokens / activeTokens) * 100;
  const wastedShare = 100 - assistantShare;

  return (
    <WidgetShell
      title="SFT −100 loss masking on a tool-use conversation"
      subtitle="Toggle masking to see which tokens actually receive cross-entropy loss and gradient updates."
    >
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2 text-[12px]">
        <span className="font-mono text-muted-foreground tabular-nums">
          Assistant gradient share:{" "}
          <strong className={maskNonAssistant ? "text-good" : "text-warn"}>
            {assistantShare.toFixed(0)}%
          </strong>{" "}
          · Wasted on prompts/tools:{" "}
          <strong className={maskNonAssistant ? "text-foreground" : "text-destructive"}>
            {wastedShare.toFixed(0)}%
          </strong>
        </span>
        <label className="flex cursor-pointer items-center gap-2 text-muted-foreground">
          <span>Mask non-assistant (−100)</span>
          <Switch checked={maskNonAssistant} onCheckedChange={setMaskNonAssistant} />
        </label>
      </div>

      <div className="space-y-2">
        {turns.map((t, i) => {
          const isAsst = t.role === "assistant";
          const masked = maskNonAssistant && !isAsst;
          return (
            <div
              key={i}
              className={cn(
                "flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 font-mono text-[11.5px] transition-opacity",
                masked
                  ? "border-dashed border-border bg-muted/30 opacity-55"
                  : isAsst
                    ? "border-good/45 bg-good/10"
                    : "border-warn/45 bg-warn/10",
              )}
            >
              <div className="min-w-0 flex-1">
                <span className="mr-2 rounded bg-secondary px-1.5 py-0.5 text-[10.5px] uppercase text-muted-foreground">
                  &lt;|{t.role}|&gt;
                </span>
                <span className={cn("break-all", masked ? "line-through text-muted-foreground" : "text-foreground")}>
                  {t.text}
                </span>
              </div>
              <span
                className={cn(
                  "shrink-0 rounded-full border px-2 py-0.5 text-[10.5px] tabular-nums",
                  masked
                    ? "border-border text-muted-foreground"
                    : isAsst
                      ? "border-good/50 text-good"
                      : "border-warn/50 text-warn",
                )}
              >
                {masked ? `target = −100 (${t.tokens} tok)` : `loss ON (${t.tokens} tok)`}
              </span>
            </div>
          );
        })}
      </div>

      <div className="mt-4">
        <div className="flex h-3 w-full overflow-hidden rounded-full bg-secondary">
          <div
            className="h-full bg-good transition-all duration-300"
            style={{ width: `${assistantShare}%` }}
          />
          {wastedShare > 0 && (
            <div
              className="h-full bg-warn transition-all duration-300"
              style={{ width: `${wastedShare}%` }}
            />
          )}
        </div>
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-muted-foreground tabular-nums">
          <span>
            Active loss tokens: <strong className="text-foreground">{activeTokens}</strong> / {totalTokens}
          </span>
          <span>
            {maskNonAssistant
              ? "100% of gradient capacity trains assistant tool calls & answers"
              : `${wastedShare.toFixed(0)}% of gradient capacity wasted memorizing user prompts & random JSON`}
          </span>
        </div>
      </div>
    </WidgetShell>
  );
});

const LoraDpoLabWidget = memo(function LoraDpoLabWidget() {
  const [rank, setRank] = useState(8);
  const [beta, setBeta] = useState(0.1);
  const [logRatioGap, setLogRatioGap] = useState(6.0);

  // Small 114M preset (12 layers, d=768, 4 kv heads, d_ff=2048): 7 adapted matrices per layer
  const layers = 12;
  const d = 768;
  const kv = 256;
  const ff = 2048;
  const baseTotalM = 114.1;
  // Each Linear(in, out) adds r * (in + out) LoRA parameters
  const loraPerLayer =
    rank * (d + d) + // wq
    rank * (d + kv) + // wk
    rank * (d + kv) + // wv
    rank * (d + d) + // wo
    rank * (d + ff) + // w_gate
    rank * (d + ff) + // w_up
    rank * (ff + d); // w_down
  const loraParamsM = (layers * loraPerLayer) / 1e6;
  const trainablePct = (loraParamsM / baseTotalM) * 100;

  // DPO loss L = -log(sigmoid(beta * delta)), gradient factor = beta * (1 - sigmoid(beta * delta))
  const margin = beta * logRatioGap;
  const sigmoid = (z: number) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  const prefProb = sigmoid(margin);
  const dpoLossVal = -Math.log(Math.max(1e-9, prefProb));
  const gradScale = beta * (1 - prefProb);

  const dMin = -12;
  const dMax = 18;
  const sx = (delta: number) => 42 + ((delta - dMin) / (dMax - dMin)) * 560;
  const sy = (loss: number) => 154 - (Math.min(3.0, loss) / 3.0) * 124;

  const curvePts = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i <= 75; i++) {
      const delta = dMin + (i / 75) * (dMax - dMin);
      const p = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, beta * delta))));
      const l = -Math.log(Math.max(1e-9, p));
      pts.push(`${sx(delta).toFixed(1)},${sy(l).toFixed(1)}`);
    }
    return pts.join(" ");
  }, [beta]);

  return (
    <WidgetShell
      title="LoRA trainable footprint & DPO preference curve"
      subtitle="Adjust LoRA rank r to see adapter parameter savings, and slide β and log-ratio gap Δ to watch the DPO loss."
    >
      <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <ControlSlider
          label="LoRA rank (r)"
          value={rank}
          display={`r = ${rank} (${trainablePct.toFixed(1)}% params)`}
          min={2}
          max={32}
          step={2}
          onChange={setRank}
        />
        <ControlSlider
          label="DPO β (KL tether)"
          value={beta}
          display={`β = ${beta.toFixed(2)}`}
          min={0.02}
          max={0.5}
          step={0.02}
          onChange={setBeta}
        />
        <ControlSlider
          label="Log-ratio gap (Δ)"
          value={logRatioGap}
          display={`${logRatioGap >= 0 ? "+" : ""}${logRatioGap.toFixed(1)}`}
          min={-12}
          max={18}
          step={0.5}
          onChange={setLogRatioGap}
        />
      </div>

      <svg
        viewBox="0 0 640 185"
        className="w-full rounded-lg border border-border bg-card font-mono"
      >
        <text x={42} y={18} fill="var(--foreground)" fontSize={10.5}>
          DPO loss −log σ(β · Δ) vs log-ratio gap Δ (dashed = ln 2 ≈ 0.693 at Δ = 0)
        </text>
        <line x1={42} y1={154} x2={602} y2={154} stroke="var(--border)" />
        <line x1={sx(0)} y1={28} x2={sx(0)} y2={154} stroke="var(--border)" strokeDasharray="3 3" />
        <line
          x1={42}
          y1={sy(Math.LN2)}
          x2={602}
          y2={sy(Math.LN2)}
          stroke="var(--border)"
          strokeDasharray="3 3"
        />
        <polyline fill="none" stroke="var(--c1)" strokeWidth={2.2} points={curvePts} />
        <circle
          cx={sx(logRatioGap)}
          cy={sy(dpoLossVal)}
          r={5}
          fill={margin > 0 ? "var(--good)" : "var(--destructive)"}
          stroke="var(--background)"
          strokeWidth={1.5}
        />
        <text x={sx(0) + 5} y={168} fill="var(--muted-foreground)" fontSize={9.5}>
          Δ = 0 (π = π_ref)
        </text>
        <text x={600} y={168} fill="var(--good)" fontSize={9.5} textAnchor="end">
          prefers chosen →
        </text>
        <text x={44} y={168} fill="var(--destructive)" fontSize={9.5}>
          ← prefers rejected
        </text>
      </svg>

      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[11.5px] text-muted-foreground tabular-nums">
        <span>
          LoRA params (114M base): <strong className="text-foreground">{loraParamsM.toFixed(2)}M</strong> ({trainablePct.toFixed(1)}%)
        </span>
        <span>
          reward margin β·Δ <strong className={margin >= 0 ? "text-good" : "text-destructive"}>{margin >= 0 ? "+" : ""}{margin.toFixed(2)}</strong>
        </span>
        <span>
          P(chosen) <strong className="text-foreground">{(prefProb * 100).toFixed(1)}%</strong>
        </span>
        <span>
          DPO loss <strong className="text-foreground">{dpoLossVal.toFixed(3)}</strong> (grad weight {gradScale.toFixed(3)})
        </span>
      </div>
    </WidgetShell>
  );
});

const WIDGETS: Record<string, React.ComponentType> = {
  "loss-bowl": LossBowlWidget,
  "linear-fit": LinearFitWidget,
  "cross-entropy": CrossEntropyWidget,
  "model-sizer": ModelSizerWidget,
  "stability-lab": StabilityLabWidget,
  "rope-gqa": RopeGqaWidget,
  "kv-sampling": KvSamplingWidget,
  "training-step-lab": TrainingStepLabWidget,
  "lr-schedule-lab": LrScheduleLabWidget,
  "moe-router": MoeRouterWidget,
  "mla-cache": MlaCacheWidget,
  "ppo-clip-lab": PpoClipLabWidget,
  "sft-mask-lab": SftMaskLabWidget,
  "lora-dpo-lab": LoraDpoLabWidget,
};

export function LessonWidget({ name }: { name: string }) {
  const key = name.trim().toLowerCase();
  const Comp = WIDGETS[key];
  if (!Comp) {
    return (
      <div className={cn("my-4 rounded-lg border border-dashed border-border p-4 font-mono text-xs text-muted-foreground")}>
        Unknown widget: {key}
      </div>
    );
  }
  return <Comp />;
}
