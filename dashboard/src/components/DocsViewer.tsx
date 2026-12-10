import "katex/dist/katex.min.css";
import {
  ArrowLeft,
  ArrowRight,
  BookOpen,
  Check,
  ChevronDown,
  Copy,
  Search,
  Terminal,
  X,
} from "lucide-react";
import mermaid from "mermaid";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { Children, isValidElement, memo, useEffect, useId, useMemo, useRef, useState } from "react";
import Markdown, { type Components } from "react-markdown";
import rehypeKatex from "rehype-katex";
import rehypeRaw from "rehype-raw";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { useTapTooltip } from "@/components/InfoTip";
import { LessonRunner } from "@/components/LessonRunner";
import { LessonWidget } from "@/components/LessonWidgets";
import type { DocEntry } from "@/lib/types";
import { cn, copyText } from "@/lib/utils";

interface DocsViewerProps {
  docs: DocEntry[];
  dark: boolean;
}

const MERMAID_CACHE = new Map<string, string>();
let lastMermaidDark: boolean | null = null;

function ensureMermaidTheme(dark: boolean) {
  if (lastMermaidDark === dark) return;
  lastMermaidDark = dark;
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: "strict",
    theme: "base",
    themeVariables: dark
      ? {
          background: "#181818",
          primaryColor: "#202020",
          primaryTextColor: "#ededed",
          primaryBorderColor: "#3a3a3a",
          lineColor: "#707070",
          secondaryColor: "#242424",
          tertiaryColor: "#181818",
          fontFamily: '"Geist Variable", -apple-system, sans-serif',
          fontSize: "13px",
        }
      : {
          background: "#ffffff",
          primaryColor: "#fafafa",
          primaryTextColor: "#171717",
          primaryBorderColor: "#d4d4d4",
          lineColor: "#a3a3a3",
          secondaryColor: "#f2f2f2",
          tertiaryColor: "#ffffff",
          fontFamily: '"Geist Variable", -apple-system, sans-serif',
          fontSize: "13px",
        },
    flowchart: { curve: "basis", padding: 14, htmlLabels: true },
  });
}

const MermaidDiagram = memo(function MermaidDiagram({
  chart,
  dark,
}: {
  chart: string;
  dark: boolean;
}) {
  const uid = useId().replace(/:/g, "");
  const cacheKey = `${dark ? "d" : "l"}:${chart}`;
  const [svg, setSvg] = useState<string>(() => MERMAID_CACHE.get(cacheKey) ?? "");
  const [error, setError] = useState<string>("");

  useEffect(() => {
    const cached = MERMAID_CACHE.get(cacheKey);
    if (cached) {
      setSvg(cached);
      setError("");
      return;
    }

    let cancelled = false;
    ensureMermaidTheme(dark);

    mermaid
      .render(`mmd-${uid}-${dark ? "d" : "l"}`, chart)
      .then(({ svg: out }) => {
        MERMAID_CACHE.set(cacheKey, out);
        if (!cancelled) {
          setSvg(out);
          setError("");
        }
      })
      .catch((err) => {
        if (!cancelled) setError(String(err));
      });

    return () => {
      cancelled = true;
    };
  }, [cacheKey, chart, dark, uid]);

  if (error) {
    return (
      <pre className="my-4 overflow-x-auto rounded-lg border border-border bg-background/70 p-4 font-mono text-xs text-muted-foreground">
        {chart}
      </pre>
    );
  }

  return (
    <div
      className="my-5 flex min-h-[110px] items-center justify-center overflow-x-auto rounded-xl border border-border bg-background/60 p-4 [&_svg]:h-auto [&_svg]:max-w-full"
      dangerouslySetInnerHTML={{ __html: svg }}
    />
  );
});

const CODE_LABELS: Record<string, { label: string; isShell: boolean }> = {
  bash: { label: "Terminal · run from repo root or via your agent", isShell: true },
  sh: { label: "Terminal · run from repo root or via your agent", isShell: true },
  shell: { label: "Terminal · run from repo root or via your agent", isShell: true },
  python: { label: "Python · reference", isShell: false },
  py: { label: "Python · reference", isShell: false },
};

const CodeBlock = memo(function CodeBlock({
  lang,
  code,
  children,
}: {
  lang: string;
  code: string;
  children: React.ReactNode;
}) {
  const [copied, setCopied] = useState(false);
  const meta = CODE_LABELS[lang] ?? {
    label: lang ? lang : "Code",
    isShell: false,
  };

  const handleCopy = async () => {
    const ok = await copyText(code);
    if (!ok) return;
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="my-4 overflow-hidden rounded-lg border border-border bg-background/70">
      <div className="flex items-center justify-between border-b border-border/70 bg-muted/35 px-3.5 py-2 text-[11.5px] text-muted-foreground">
        <span className="inline-flex items-center gap-1.5 font-mono">
          {meta.isShell && <Terminal className="h-3.5 w-3.5 text-muted-foreground" />}
          <span>{meta.label}</span>
        </span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
        >
          {copied ? <Check className="h-3 w-3 text-good" /> : <Copy className="h-3 w-3" />}
          <span>{copied ? "Copied" : "Copy"}</span>
        </button>
      </div>
      <pre className="overflow-x-auto p-4">{children}</pre>
    </div>
  );
});

interface GlossaryEntry {
  term: string;
  definition: string;
}

interface GlossaryIndex {
  regex: RegExp;
  byAlias: Map<string, GlossaryEntry>;
}

function stripMd(s: string): string {
  return s.replace(/[`*~]/g, "").replace(/\s+/g, " ").trim();
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function buildGlossaryIndex(markdown: string | undefined): GlossaryIndex | null {
  if (!markdown) return null;
  const byAlias = new Map<string, GlossaryEntry>();
  const addAlias = (alias: string, entry: GlossaryEntry) => {
    const clean = alias.trim();
    if (clean.length < 3 || /[=<>()]/.test(clean)) return;
    const key = clean.toLowerCase();
    if (!byAlias.has(key)) byAlias.set(key, entry);
  };

  for (const line of markdown.split("\n")) {
    const m = line.match(/^-\s+\*\*(.+?)\*\*\s+[—–-]\s+(.+)$/);
    if (!m) continue;
    const rawHead = m[1].trim();
    const entry: GlossaryEntry = {
      term: stripMd(rawHead),
      definition: stripMd(m[2]),
    };

    const head = stripMd(rawHead);
    const paren = head.match(/^(.+?)\s*\((.+?)\)(.*)$/);
    const main = (paren ? `${paren[1]} ${paren[3]}` : head).replace(/\s+/g, " ").trim();
    addAlias(main, entry);

    if (paren) {
      const inside = paren[2].trim();
      if (!/[=/*]/.test(inside) && inside.length <= 40) {
        addAlias(inside, entry);
        if (paren[3].trim()) addAlias(`${inside} ${paren[3].trim()}`, entry);
      }
      if (paren[1].trim() !== main) addAlias(paren[1].trim(), entry);
    }

    // Handle natural variants like "KV Cache" -> "KV-cache"/"KVCache", "Prefill vs Decode", "FLOPs & 6ND"
    if (main.includes(" vs ")) {
      for (const part of main.split(" vs ")) addAlias(part, entry);
    }
    if (main.includes(" & ")) {
      for (const part of main.split(" & ")) addAlias(part, entry);
    }
    if (main.toLowerCase() === "kv cache") {
      addAlias("KV-cache", entry);
      addAlias("KVCache", entry);
    }
    if (main.toLowerCase() === "wsd") {
      addAlias("Warmup–Stable–Decay", entry);
    }
  }

  if (byAlias.size === 0) return null;
  const sorted = [...byAlias.keys()].sort((a, b) => b.length - a.length);
  const regex = new RegExp(`(?<![A-Za-z0-9_])(${sorted.map(escapeRegExp).join("|")})(?![A-Za-z0-9_])`, "gi");
  return { regex, byAlias };
}

function GlossaryTerm({
  entry,
  children,
  underline = true,
}: {
  entry: GlossaryEntry;
  children: React.ReactNode;
  underline?: boolean;
}) {
  const tip = useTapTooltip();
  return (
    <TooltipPrimitive.Root delayDuration={150} open={tip.open} onOpenChange={tip.onOpenChange}>
      <TooltipPrimitive.Trigger asChild>
        <span
          tabIndex={0}
          {...tip.triggerProps}
          className={cn(
            "cursor-help outline-none focus-visible:rounded-xs focus-visible:ring-1 focus-visible:ring-ring",
            underline &&
              "underline decoration-dotted decoration-muted-foreground/55 underline-offset-[3px] transition-colors hover:decoration-foreground",
          )}
        >
          {children}
        </span>
      </TooltipPrimitive.Trigger>
      <TooltipPrimitive.Portal>
        <TooltipPrimitive.Content
          side="top"
          sideOffset={6}
          collisionPadding={12}
          className="z-50 max-w-[300px] rounded-lg border border-border bg-popover px-3 py-2.5 text-[12px] leading-relaxed font-normal text-popover-foreground shadow-[0_8px_30px_rgba(0,0,0,0.22)] animate-in fade-in-0 zoom-in-95"
        >
          <div className="mb-1 font-medium text-foreground">{entry.term}</div>
          <div className="text-muted-foreground">{entry.definition}</div>
        </TooltipPrimitive.Content>
      </TooltipPrimitive.Portal>
    </TooltipPrimitive.Root>
  );
}

function annotateGlossary(node: React.ReactNode, index: GlossaryIndex | null): React.ReactNode {
  if (!index) return node;
  return Children.map(node, (child, i) => {
    if (typeof child !== "string") return child;
    index.regex.lastIndex = 0;
    const parts: React.ReactNode[] = [];
    let last = 0;
    let match: RegExpExecArray | null;
    while ((match = index.regex.exec(child)) !== null) {
      if (match.index > last) parts.push(child.slice(last, match.index));
      const matched = match[0];
      const entry = index.byAlias.get(matched.toLowerCase());
      if (entry) {
        parts.push(
          <GlossaryTerm key={`${i}-${match.index}`} entry={entry}>
            {matched}
          </GlossaryTerm>,
        );
      } else {
        parts.push(matched);
      }
      last = match.index + matched.length;
    }
    if (last === 0) return child;
    if (last < child.length) parts.push(child.slice(last));
    return parts;
  });
}

function slugify(text: string): string {
  return text
    .toLowerCase()
    .replace(/[`*~]/g, "")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

function nodeText(node: React.ReactNode): string {
  return Children.toArray(node)
    .map((child) => {
      if (typeof child === "string" || typeof child === "number") return String(child);
      if (isValidElement<{ children?: React.ReactNode }>(child)) {
        return nodeText(child.props.children);
      }
      return "";
    })
    .join("");
}

function extractHeadings(markdown: string): { id: string; text: string }[] {
  const out: { id: string; text: string }[] = [];
  let inFence = false;
  for (const line of markdown.split("\n")) {
    if (line.trimStart().startsWith("```")) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    const match = line.match(/^##\s+(.+)$/);
    if (!match) continue;
    const text = match[1].trim().replace(/[`*~]/g, "");
    const id = slugify(text);
    if (id) out.push({ id, text });
  }
  return out;
}

export const DocsViewer = memo(function DocsViewer({ docs, dark }: DocsViewerProps) {
  const [activeId, setActiveId] = useState<string>(
    () => localStorage.getItem("stepzero-doc") ?? "",
  );
  const [query, setQuery] = useState<string>("");
  const [menuOpen, setMenuOpen] = useState<boolean>(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  const activeDoc = docs.find((d) => d.id === activeId) ?? docs[0] ?? null;

  const { lessonDocs, referenceDocs } = useMemo(() => {
    const lessons: DocEntry[] = [];
    const refs: DocEntry[] = [];
    for (const d of docs) {
      if (d.id.startsWith("docs/lesson-")) lessons.push(d);
      else refs.push(d);
    }
    return { lessonDocs: lessons, referenceDocs: refs };
  }, [docs]);

  const lessonIdx = activeDoc ? lessonDocs.findIndex((d) => d.id === activeDoc.id) : -1;
  const prevLesson = lessonIdx > 0 ? lessonDocs[lessonIdx - 1] : null;
  const nextLesson =
    lessonIdx >= 0 && lessonIdx < lessonDocs.length - 1 ? lessonDocs[lessonIdx + 1] : null;

  const selectDoc = (id: string, scrollTop = false) => {
    setActiveId(id);
    setQuery("");
    setMenuOpen(false);
    if (scrollTop) window.scrollTo({ top: 0, behavior: "smooth" });
  };

  useEffect(() => {
    if (!menuOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

  useEffect(() => {
    if (activeDoc && activeDoc.id !== activeId) {
      setActiveId(activeDoc.id);
    }
    if (activeDoc) {
      localStorage.setItem("stepzero-doc", activeDoc.id);
    }
  }, [activeDoc, activeId]);

  const renderedContent = useMemo(() => {
    if (!activeDoc) return "";
    const q = query.trim().toLowerCase();
    if (!q) return activeDoc.content;

    const lines = activeDoc.content.split("\n");
    const out: string[] = [];
    let pendingHeading: string | null = null;
    for (const line of lines) {
      if (line.startsWith("#")) {
        pendingHeading = line;
        continue;
      }
      if (line.toLowerCase().includes(q)) {
        if (pendingHeading) {
          out.push(pendingHeading, "");
          pendingHeading = null;
        }
        out.push(line);
      }
    }
    return out.length > 0 ? out.join("\n") : `_No entries matching "${query}" in ${activeDoc.path}._`;
  }, [activeDoc, query]);

  const glossaryDoc = useMemo(
    () => docs.find((d) => d.id === "docs/GLOSSARY.md"),
    [docs],
  );
  const glossaryIndex = useMemo(
    () => (activeDoc?.id === "docs/GLOSSARY.md" ? null : buildGlossaryIndex(glossaryDoc?.content)),
    [activeDoc?.id, glossaryDoc?.content],
  );

  const headings = useMemo(() => extractHeadings(renderedContent), [renderedContent]);
  const [activeHeading, setActiveHeading] = useState<string>("");

  useEffect(() => {
    if (headings.length === 0) {
      setActiveHeading("");
      return;
    }

    let raf = 0;
    const update = () => {
      raf = 0;
      const atBottom =
        window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 24;
      if (atBottom) {
        setActiveHeading(headings[headings.length - 1].id);
        return;
      }

      const threshold = 156;
      let current = headings[0].id;
      for (const h of headings) {
        const el = document.getElementById(h.id);
        if (el && el.getBoundingClientRect().top <= threshold) {
          current = h.id;
        }
      }
      setActiveHeading(current);
    };

    const onScroll = () => {
      if (!raf) raf = window.requestAnimationFrame(update);
    };

    update();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll, { passive: true });
    return () => {
      if (raf) window.cancelAnimationFrame(raf);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
    };
  }, [headings]);

  const markdownComponents = useMemo<Components>(
    () => ({
      h1: ({ children }) => (
        <h1 className="mb-5 text-[32px] leading-tight font-semibold tracking-[-0.045em] text-foreground">
          {children}
        </h1>
      ),
      h2: ({ children }) => (
        <h2
          id={slugify(nodeText(children))}
          className="mt-12 mb-3 scroll-mt-32 text-[22px] font-semibold tracking-[-0.03em] text-foreground"
        >
          {children}
        </h2>
      ),
      h3: ({ children }) => (
        <h3 className="mt-8 mb-2 text-[16px] font-semibold tracking-[-0.015em] text-foreground">
          {children}
        </h3>
      ),
      p: ({ children }) => <p className="mb-3.5 leading-7">{annotateGlossary(children, glossaryIndex)}</p>,
      ul: ({ children }) => <ul className="mb-4 list-disc space-y-2.5 pl-4">{children}</ul>,
      ol: ({ children, start }) => (
        <ol start={start} className="mb-4 list-decimal space-y-2 pl-5">
          {children}
        </ol>
      ),
      li: ({ children }) => <li className="leading-relaxed">{annotateGlossary(children, glossaryIndex)}</li>,
      hr: () => <hr className="my-6 border-border/70" />,
      a: ({ href, children }) => (
        <a
          href={href}
          target={href?.startsWith("http") ? "_blank" : undefined}
          rel="noreferrer"
          className="text-link underline decoration-link/40 underline-offset-4 hover:decoration-link"
        >
          {children}
        </a>
      ),
      strong: ({ children }) => (
        <strong className="font-semibold text-foreground">
          {annotateGlossary(children, glossaryIndex)}
        </strong>
      ),
      em: ({ children }) => <em>{annotateGlossary(children, glossaryIndex)}</em>,
      code: ({ className, children }) => {
        const text = String(children).replace(/\n$/, "");
        if (className === "language-mermaid") {
          return <MermaidDiagram chart={text} dark={dark} />;
        }
        if (className === "language-widget") {
          return <LessonWidget name={text} />;
        }
        if (className === "language-run") {
          return <LessonRunner raw={text} />;
        }
        if (className) {
          return (
            <code className="block font-mono text-[12px] leading-6 text-foreground">
              {children}
            </code>
          );
        }
        const inlineCode = (
          <code className="rounded-[4px] border border-border bg-secondary px-1.5 py-px font-mono text-[0.85em] text-foreground">
            {children}
          </code>
        );
        const entry = glossaryIndex?.byAlias.get(text.trim().toLowerCase());
        if (entry) {
          return (
            <GlossaryTerm entry={entry} underline={false}>
              <code className="rounded-[4px] border border-dashed border-muted-foreground/50 bg-secondary px-1.5 py-px font-mono text-[0.85em] text-foreground transition-colors hover:border-foreground">
                {children}
              </code>
            </GlossaryTerm>
          );
        }
        return inlineCode;
      },
      pre: ({ children }) => {
        if (isValidElement<{ className?: string; children?: React.ReactNode }>(children)) {
          const cls = children.props.className ?? "";
          if (cls === "language-mermaid" || cls === "language-widget" || cls === "language-run") {
            return <>{children}</>;
          }
          const lang = cls.startsWith("language-") ? cls.slice("language-".length).toLowerCase() : "";
          const code = String(children.props.children ?? "").replace(/\n$/, "");
          return (
            <CodeBlock lang={lang} code={code}>
              {children}
            </CodeBlock>
          );
        }
        return (
          <pre className="my-4 overflow-x-auto rounded-lg border border-border bg-background/70 p-4">
            {children}
          </pre>
        );
      },
      table: ({ children }) => (
        <div className="my-4 overflow-x-auto rounded-lg border border-border">
          <table className="w-full border-collapse text-left text-[12.5px]">{children}</table>
        </div>
      ),
      thead: ({ children }) => (
        <thead className="border-b border-border bg-muted/50 text-[11.5px] text-muted-foreground">
          {children}
        </thead>
      ),
      th: ({ children }) => <th className="px-3.5 py-2.5 font-medium">{children}</th>,
      td: ({ children }) => (
        <td className="border-t border-border/60 px-3.5 py-2.5 align-top">
          {annotateGlossary(children, glossaryIndex)}
        </td>
      ),
      details: ({ children }) => (
        <details className="group my-3 rounded-lg border border-border bg-secondary/40 px-4 py-2.5 text-[14px]">
          {children}
        </details>
      ),
      summary: ({ children }) => (
        <summary className="cursor-pointer select-none text-[13px] font-medium text-muted-foreground transition-colors hover:text-foreground group-open:mb-2 group-open:text-foreground">
          {children}
        </summary>
      ),
    }),
    [dark, glossaryIndex],
  );

  if (docs.length === 0) {
    return (
      <div className="panel-surface rounded-xl px-6 py-16 text-center text-[13px] text-muted-foreground">
        No Markdown notes found in <code className="font-mono text-foreground">docs/</code> yet.
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-[1160px] space-y-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div ref={menuRef} className="relative w-full sm:w-auto sm:min-w-[320px]">
          <button
            type="button"
            onClick={() => setMenuOpen((o) => !o)}
            aria-haspopup="listbox"
            aria-expanded={menuOpen}
            className="flex h-9 w-full items-center justify-between gap-3 rounded-md border border-border bg-card px-3 text-left text-[13px] text-foreground transition-colors hover:border-input focus:ring-2 focus:ring-ring focus:outline-none"
          >
            <span className="flex min-w-0 items-center gap-2">
              <BookOpen className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
              <span className="truncate font-medium">{activeDoc?.title ?? "Select lesson"}</span>
            </span>
            <ChevronDown
              className={cn(
                "h-4 w-4 shrink-0 text-muted-foreground transition-transform",
                menuOpen && "rotate-180",
              )}
            />
          </button>

          {menuOpen && (
            <div
              role="listbox"
              aria-label="Lessons and reference"
              className="absolute left-0 z-30 mt-1.5 w-full min-w-[320px] max-w-[420px] overflow-hidden rounded-lg border border-border bg-popover py-1.5 shadow-xl"
            >
              {[
                { label: "Lessons", items: lessonDocs },
                { label: "Reference", items: referenceDocs },
              ]
                .filter((g) => g.items.length > 0)
                .map((group, idx) => (
                  <div key={group.label} className={cn(idx > 0 && "mt-1 border-t border-border pt-1")}>
                    <div className="px-3 py-1 font-mono text-[10.5px] uppercase tracking-wider text-muted-foreground">
                      {group.label}
                    </div>
                    {group.items.map((doc) => {
                      const active = doc.id === activeDoc?.id;
                      return (
                        <button
                          key={doc.id}
                          type="button"
                          role="option"
                          aria-selected={active}
                          onClick={() => selectDoc(doc.id, true)}
                          className={cn(
                            "flex w-full items-center justify-between gap-3 px-3 py-2 text-left text-[13px] transition-colors",
                            active
                              ? "bg-secondary font-medium text-foreground"
                              : "text-foreground/85 hover:bg-accent/70 hover:text-foreground",
                          )}
                        >
                          <span className="truncate">{doc.title}</span>
                          {active && <Check className="h-3.5 w-3.5 shrink-0 text-foreground" />}
                        </button>
                      );
                    })}
                  </div>
                ))}
            </div>
          )}
        </div>

        <div className="flex h-9 w-full items-center gap-2 rounded-md border border-border bg-background px-3 focus-within:ring-2 focus-within:ring-ring sm:w-56 sm:shrink-0">
          <Search className="h-4 w-4 shrink-0 text-muted-foreground" />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search this lesson"
            className="min-w-0 flex-1 bg-transparent text-[13px] text-foreground placeholder:text-muted-foreground focus:outline-none"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              className="text-muted-foreground hover:text-foreground"
              aria-label="Clear search"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {activeDoc && (
        <div className="flex items-start gap-8">
          <article className="min-w-0 flex-1 rounded-xl border border-border bg-card px-5 py-6 sm:px-10 sm:py-9">
            <div className="mb-6 flex items-center justify-between font-mono text-[12px] text-muted-foreground">
              <span>{activeDoc.path}</span>
              <span>Updated {new Date(activeDoc.updatedAt).toLocaleDateString()}</span>
            </div>

            <div className="text-[15px] leading-7 text-foreground/90">
              <Markdown
                remarkPlugins={[remarkGfm, remarkMath]}
                rehypePlugins={[rehypeRaw, rehypeKatex]}
                components={markdownComponents}
              >
                {renderedContent}
              </Markdown>
            </div>

            {(prevLesson || nextLesson) && (
              <div className="mt-12 flex flex-col gap-3 border-t border-border pt-6 sm:flex-row sm:items-center sm:justify-between">
                {prevLesson ? (
                  <button
                    type="button"
                    onClick={() => selectDoc(prevLesson.id, true)}
                    className="group flex flex-col items-start rounded-lg border border-border bg-background px-4 py-3 text-left transition-colors hover:border-input hover:bg-secondary/50"
                  >
                    <span className="inline-flex items-center gap-1.5 text-[11.5px] text-muted-foreground">
                      <ArrowLeft className="h-3.5 w-3.5 transition-transform group-hover:-translate-x-0.5" />
                      <span>Previous</span>
                    </span>
                    <span className="mt-1 text-[13.5px] font-medium text-foreground">
                      {prevLesson.title}
                    </span>
                  </button>
                ) : (
                  <div />
                )}

                {nextLesson && (
                  <button
                    type="button"
                    onClick={() => selectDoc(nextLesson.id, true)}
                    className="group flex flex-col items-end rounded-lg border border-border bg-background px-4 py-3 text-right transition-colors hover:border-input hover:bg-secondary/50 sm:ml-auto"
                  >
                    <span className="inline-flex items-center gap-1.5 text-[11.5px] text-muted-foreground">
                      <span>Next lesson</span>
                      <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
                    </span>
                    <span className="mt-1 text-[13.5px] font-medium text-foreground">
                      {nextLesson.title}
                    </span>
                  </button>
                )}
              </div>
            )}
          </article>

          {headings.length >= 2 && (
            <aside
              aria-label="On this page"
              className="sticky top-32 hidden w-56 shrink-0 xl:block"
            >
              <div className="mb-2.5 text-[11.5px] font-medium text-foreground">On this page</div>
              <nav className="border-l border-border">
                <ul className="space-y-1.5">
                  {headings.map((h) => {
                    const isActive = h.id === activeHeading;
                    return (
                      <li key={h.id}>
                        <a
                          href={`#${h.id}`}
                          onClick={() => setActiveHeading(h.id)}
                          aria-current={isActive ? "location" : undefined}
                          className={cn(
                            "-ml-px block border-l py-0.5 pl-3 text-[12.5px] leading-snug transition-colors",
                            isActive
                              ? "border-foreground font-medium text-foreground"
                              : "border-transparent text-muted-foreground hover:border-muted-foreground/50 hover:text-foreground",
                          )}
                        >
                          {h.text}
                        </a>
                      </li>
                    );
                  })}
                </ul>
              </nav>
            </aside>
          )}
        </div>
      )}
    </div>
  );
});
