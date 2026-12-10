import { Info } from "lucide-react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { useState } from "react";
import { cn } from "@/lib/utils";

interface InfoTipProps {
  text: string;
  className?: string;
  side?: "top" | "bottom" | "left" | "right";
}

// Radix tooltips open on hover and keyboard focus only, so they never open on a touch
// screen. This keeps the hover behavior and also opens the tooltip on tap or click; a tap
// anywhere else closes it. The tap is not passed on, so an icon inside a button (a tab, for
// example) does not also trigger that button.
export function useTapTooltip() {
  const [open, setOpen] = useState(false);
  return {
    open,
    onOpenChange: setOpen,
    triggerProps: {
      onClick: (e: React.MouseEvent) => {
        e.preventDefault();
        e.stopPropagation();
        setOpen(true);
      },
      // Radix closes an open tooltip when its trigger is pressed; skip that so a tap opens it.
      onPointerDown: (e: React.PointerEvent) => e.preventDefault(),
    },
  };
}

export function InfoTip({ text, className, side = "top" }: InfoTipProps) {
  const tip = useTapTooltip();
  return (
    <TooltipPrimitive.Root delayDuration={120} open={tip.open} onOpenChange={tip.onOpenChange}>
      <TooltipPrimitive.Trigger asChild>
        <span
          role="note"
          aria-label={text}
          {...tip.triggerProps}
          className={cn(
            "inline-flex cursor-help items-center justify-center text-muted-foreground/55 transition-colors hover:text-foreground",
            className,
          )}
        >
          <Info className="h-3.5 w-3.5" />
        </span>
      </TooltipPrimitive.Trigger>
      <TooltipPrimitive.Portal>
        <TooltipPrimitive.Content
          side={side}
          sideOffset={8}
          collisionPadding={12}
          className="z-50 max-w-[270px] rounded-lg border border-border bg-popover px-3 py-2 text-[12px] leading-relaxed font-normal text-popover-foreground shadow-[0_8px_30px_rgba(0,0,0,0.2)] animate-in fade-in-0 zoom-in-95"
        >
          {text}
        </TooltipPrimitive.Content>
      </TooltipPrimitive.Portal>
    </TooltipPrimitive.Root>
  );
}
