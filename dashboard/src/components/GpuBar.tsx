import { Menu, Moon, Sun } from "lucide-react";
import type { GpuStatus } from "@/lib/types";
import { cn } from "@/lib/utils";

interface GpuBarProps {
  gpu: GpuStatus | null;
  history: GpuStatus[];
  connected: boolean;
  dark: boolean;
  onToggleTheme: () => void;
  onOpenSidebar: () => void;
}

export function GpuBar({
  gpu,
  history,
  connected,
  dark,
  onToggleTheme,
  onOpenSidebar,
}: GpuBarProps) {
  return (
    <header className="sticky top-0 z-30 h-14 border-b border-border bg-background/80 backdrop-blur-md">
      <div className="flex h-full items-center justify-between gap-4 px-4 lg:px-5">
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            onClick={onOpenSidebar}
            aria-label="Open runs"
            className="flex h-8 w-8 items-center justify-center rounded-md text-muted-foreground hover:bg-accent hover:text-foreground lg:hidden"
          >
            <Menu className="h-4 w-4" />
          </button>
          <div className="flex items-center gap-2">
            <svg viewBox="0 0 24 24" className="h-[18px] w-[18px] text-foreground" aria-hidden>
              <path
                d="M4 4 C 6 14, 10 18, 20 19"
                fill="none"
                stroke="currentColor"
                strokeWidth={2.5}
                strokeLinecap="round"
              />
            </svg>
            <span className="text-[15px] font-semibold tracking-[-0.03em]">stepzero</span>
          </div>
          {gpu?.host && (
            <>
              <span className="text-[18px] font-light text-border select-none">/</span>
              <span className="truncate text-[13px] text-muted-foreground">{gpu.host}</span>
            </>
          )}
        </div>

        <div className="flex items-center gap-1 text-[13px] tabular-nums">
          <div className="mr-3 hidden items-center gap-4 text-muted-foreground md:flex">
            {!gpu ? (
              <span>Connecting…</span>
            ) : (
              <>
                <span className="font-medium text-foreground">
                  {gpu.name.replace("NVIDIA GeForce ", "")}
                </span>
                {gpu.available ? (
                  <>
                    <Readout label="GPU" value={`${gpu.utilPct}%`} />
                    <UsageGraph
                      label="VRAM"
                      color="var(--c1)"
                      used={gpu.memUsedGb}
                      total={gpu.memTotalGb}
                      samples={history.map((h) => h.memUsedGb)}
                    />
                    {gpu.ramTotalGb > 0 && (
                      <UsageGraph
                        label="RAM"
                        color="var(--c2)"
                        used={gpu.ramUsedGb}
                        total={gpu.ramTotalGb}
                        samples={history.map((h) => h.ramUsedGb)}
                      />
                    )}
                    <span className="hidden xl:inline">
                      {Math.round(gpu.tempC)}°C · {gpu.powerW} W
                    </span>
                  </>
                ) : gpu.ramTotalGb > 0 ? (
                  <UsageGraph
                    label="Memory"
                    color="var(--c2)"
                    used={gpu.ramUsedGb}
                    total={gpu.ramTotalGb}
                    samples={history.map((h) => h.ramUsedGb)}
                  />
                ) : (
                  <span>{gpu.memTotalGb.toFixed(0)} GB unified memory</span>
                )}
              </>
            )}
          </div>

          <span
            className="mr-1 flex h-8 items-center gap-2 px-2 text-muted-foreground"
            title={connected ? "Receiving live updates" : "Lost connection to the server"}
          >
            <span
              className={cn("h-2 w-2 rounded-full", connected ? "bg-good" : "bg-warn")}
            />
            <span className="hidden sm:inline">{connected ? "Live" : "Offline"}</span>
          </span>

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label="Toggle theme"
            className="flex h-8 w-8 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
          >
            {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </div>
    </header>
  );
}

// Live usage over the last two minutes, drawn on a 0-to-total scale so the height of the
// line is the fraction of memory in use.
function UsageGraph({
  label,
  color,
  used,
  total,
  samples,
}: {
  label: string;
  color: string;
  used: number;
  total: number;
  samples: number[];
}) {
  const w = 72;
  const h = 22;
  const pts = samples.length > 1 ? samples : [used, used];
  const y = (v: number) => h - 1 - Math.min(1, Math.max(0, v / total)) * (h - 2);
  const line = pts.map((v, i) => `${((i / (pts.length - 1)) * w).toFixed(1)},${y(v).toFixed(1)}`);
  const peak = Math.max(...pts);
  return (
    <span
      className="flex items-center gap-2"
      title={`${label}: ${used.toFixed(1)} of ${total.toFixed(0)} GB in use (${Math.round(
        (used / total) * 100,
      )}%). Peak over the last 2 minutes: ${peak.toFixed(1)} GB.`}
    >
      <span>{label}</span>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        width={w}
        height={h}
        className="rounded-[4px] border border-border bg-card"
        aria-hidden
      >
        <polygon points={`0,${h} ${line.join(" ")} ${w},${h}`} fill={color} opacity={0.18} />
        <polyline
          points={line.join(" ")}
          fill="none"
          stroke={color}
          strokeWidth={1.5}
          strokeLinejoin="round"
          strokeLinecap="round"
        />
      </svg>
      <span className="text-foreground">
        {used.toFixed(1)}
        <span className="text-muted-foreground"> / {total.toFixed(0)} GB</span>
      </span>
    </span>
  );
}

function Readout({ label, value }: { label: string; value: string }) {
  return (
    <span>
      {label} <span className="text-foreground">{value}</span>
    </span>
  );
}
