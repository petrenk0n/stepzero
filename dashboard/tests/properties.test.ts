import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import fs from "node:fs";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import Markdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import rehypeRaw from "rehype-raw";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { initialSelection } from "../src/lib/format";
import { macUsedBytes } from "../src/lib/hostMemory";
import type { RunSummary } from "../src/lib/types";

const DASHBOARD_DIR = path.resolve(import.meta.dir, "..");
const REPO_ROOT = path.resolve(DASHBOARD_DIR, "..");
const DOCS_DIR = path.join(REPO_ROOT, "docs");

// 1. Live server security properties (DNS rebinding, CORS, CSRF, Content-Type, path traversal)
describe("dashboard server security properties", () => {
  const port = 18080 + Math.floor(Math.random() * 1000);
  const baseUrl = `http://127.0.0.1:${port}`;
  let proc: Bun.Subprocess<"ignore", "pipe", "pipe"> | null = null;

  beforeAll(async () => {
    proc = Bun.spawn([process.execPath, "run", "server.ts"], {
      cwd: DASHBOARD_DIR,
      env: { ...process.env, PORT: String(port), HOST: "127.0.0.1" },
      stdout: "pipe",
      stderr: "pipe",
    });
    for (let i = 0; i < 40; i++) {
      try {
        const res = await fetch(`${baseUrl}/api/runs`);
        if (res.ok) return;
      } catch {}
      await Bun.sleep(100);
    }
    throw new Error("Dashboard server failed to start for security property tests");
  });

  afterAll(() => {
    try {
      proc?.kill("SIGTERM");
    } catch {}
  });

  test("rejects arbitrary attacker Host headers (DNS rebinding)", async () => {
    const evilHosts = [
      "attacker.example:8080",
      "localhost.attacker.example:8080",
      "127.0.0.1.nip.io:8080",
      "192.168.1.99:8080",
      "evil.local",
      "[localhost",
      "[localhost]x.attacker.example",
      "[]",
      "",
    ];
    for (const host of evilHosts) {
      const res = await fetch(`${baseUrl}/api/runs`, { headers: { Host: host } });
      expect(res.status).toBe(403);
    }
    const ok = await fetch(`${baseUrl}/api/runs`);
    expect(ok.status).toBe(200);
  });

  test("never emits wildcard CORS headers and blocks OPTIONS preflight", async () => {
    for (const route of ["/api/runs", "/api/docs", "/api/jobs", "/api/gpu"]) {
      const res = await fetch(`${baseUrl}${route}`);
      expect(res.headers.get("access-control-allow-origin")).toBeNull();
    }
    const preflight = await fetch(`${baseUrl}/api/jobs`, {
      method: "OPTIONS",
      headers: { Origin: "https://evil.example" },
    });
    expect(preflight.status).toBe(403);
    expect(preflight.headers.get("access-control-allow-origin")).toBeNull();
  });

  test("rejects cross-origin POST and DELETE mutations", async () => {
    const evilOrigins = ["https://evil.example", "http://127.0.0.1:9999", "null"];
    for (const origin of evilOrigins) {
      const postRes = await fetch(`${baseUrl}/api/jobs`, {
        method: "POST",
        headers: { Origin: origin, "Content-Type": "application/json" },
        body: JSON.stringify({ kind: "bench_gpu" }),
      });
      expect(postRes.status).toBe(403);

      const delRes = await fetch(`${baseUrl}/api/runs/fake-run`, {
        method: "DELETE",
        headers: { Origin: origin },
      });
      expect(delRes.status).toBe(403);
    }

    const crossSiteRes = await fetch(`${baseUrl}/api/jobs`, {
      method: "POST",
      headers: { "Sec-Fetch-Site": "cross-site", "Content-Type": "application/json" },
      body: JSON.stringify({ kind: "bench_gpu" }),
    });
    expect(crossSiteRes.status).toBe(403);
  });

  test("requires application/json on POST /api/jobs", async () => {
    for (const ct of ["text/plain", "application/x-www-form-urlencoded", ""]) {
      const res = await fetch(`${baseUrl}/api/jobs`, {
        method: "POST",
        headers: ct ? { "Content-Type": ct } : {},
        body: "kind=bench_gpu",
      });
      expect(res.status).toBe(415);
    }
  });

  test("blocks path traversal on /api/source and /api/runs DELETE", async () => {
    for (const bad of ["../etc/passwd", "server.ts", "../../README.md", "", "toString"]) {
      const res = await fetch(`${baseUrl}/api/source?kind=${encodeURIComponent(bad)}`);
      expect(res.status).toBe(404);
    }
    for (const badRun of ["..%2FREADME.md", ".", ".."]) {
      const res = await fetch(`${baseUrl}/api/runs/${badRun}`, { method: "DELETE" });
      expect([400, 404, 405]).toContain(res.status);
    }
  });

  test("GRPO, safety, tokenizer, and eval jobs reject every out-of-range or unknown argument", async () => {
    const post = (body: unknown) =>
      fetch(`${baseUrl}/api/jobs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    // Only invalid specs are sent, so no job is ever started by this test.
    const bad: Record<string, unknown>[] = [
      { kind: "train_grpo", updates: 0 },
      { kind: "train_grpo", updates: 2.5 },
      { kind: "train_grpo", group_size: 1 },
      { kind: "train_grpo", group_size: 500 },
      { kind: "train_grpo", beta: -1 },
      { kind: "train_grpo", lr: 5 },
      { kind: "train_grpo", verifier: "none" },
      { kind: "train_grpo", verifier: "strict; rm -rf /" },
      { kind: "train_grpo", sampler_precision: "fp16" },
      { kind: "train_grpo", sampler_precision: "bf16 --runs-dir /tmp" },
      { kind: "train_grpo", sampler_precision: 16 },
      { kind: "train_grpo", name: "../escape" },
      { kind: "train_grpo", name: "--runs-dir=/tmp" },
      { kind: "train_safety", variant: "jailbreak" },
      { kind: "train_safety", variant: "refusal --steps 9" },
      { kind: "train_safety", variant: "refusal", steps: 1e9 },
      { kind: "train_safety", variant: "refusal", base_steps: "many" },
      { kind: "train_safety", variant: "refusal", name: "a b" },
      { kind: "train_tokenizer", vocab_size: 255 },
      { kind: "train_tokenizer", vocab_size: 50000 },
      { kind: "train_tokenizer", vocab_size: "1024 --runs-dir /tmp" },
      { kind: "train_tokenizer", steps: 1.5 },
      { kind: "train_tokenizer", name: "../escape" },
      { kind: "eval_study", seed: -1 },
      { kind: "eval_study", steps: 1e9 },
      { kind: "eval_study", leak: "yes" },
      { kind: "eval_study", name: "--leak" },
      { kind: "data_study", corpus: "filthy" },
      { kind: "data_study", corpus: "clean --runs-dir /tmp" },
      { kind: "data_study", steps: 1e9 },
      { kind: "data_study", name: "../escape" },
      { kind: "train_instruct", init: "../../etc" },
      { kind: "train_instruct", init: "latest --lr 9" },
      { kind: "train_instruct", init: 7 },
      { kind: "train_instruct", steps: 1.5 },
      { kind: "train_m1", local_window: 5000 },
      { kind: "train_m1", local_window: 64, global_every: 0 },
      { kind: "train_m1", local_window: 64, attn_type: "mla" },
      { kind: "train_m1", n_loops: 9 },
      { kind: "train_m1", n_loops: "3 --no-save" },
      { kind: "train_m1", n_streams: 0 },
      { kind: "train_everything" },
      // Names every object inherits must not pass as a job kind.
      { kind: "toString" },
      { kind: "constructor" },
    ];
    for (const body of bad) {
      const res = await post(body);
      expect(res.status, JSON.stringify(body)).toBe(400);
    }
    const jobs = (await (await fetch(`${baseUrl}/api/jobs`)).json()) as { activeJobId: string | null };
    expect(jobs.activeJobId).toBeNull();
  });

  test("POST /api/generate validates content type, run id, and sampling bounds", async () => {
    const post = (body: unknown, ct = "application/json") =>
      fetch(`${baseUrl}/api/generate`, {
        method: "POST",
        headers: { "Content-Type": ct },
        body: JSON.stringify(body),
      });
    expect((await post({ runId: "x", prompt: "hi" }, "text/plain")).status).toBe(415);
    expect((await fetch(`${baseUrl}/api/generate`)).status).toBe(405);
    for (const runId of ["../runs", "..", ".", "a/b", "", 42]) {
      expect((await post({ runId, prompt: "hi" })).status).toBe(400);
    }
    expect((await post({ runId: "no-such-run", prompt: "hi" })).status).toBe(404);

    const runsDir = path.join(REPO_ROOT, "runs");
    const withModel = (
      fs.existsSync(runsDir) ? fs.readdirSync(runsDir, { withFileTypes: true }) : []
    ).find((d) => d.isDirectory() && fs.existsSync(path.join(REPO_ROOT, "runs", d.name, "model.pt")));
    if (!withModel) return;
    for (const bad of [
      { prompt: "" },
      { prompt: "x".repeat(2001) },
      { prompt: "hi", temperature: 9 },
      { prompt: "hi", topP: 0 },
      { prompt: "hi", maxNewTokens: 100000 },
      { prompt: "hi", temperature: "--runs-dir=/" },
    ]) {
      expect((await post({ runId: withModel.name, ...bad })).status).toBe(400);
    }
  });
});

// 2. CSS & Tailwind v4 properties (prevents silent missing utilities like bg-c4)
describe("CSS & dependency properties", () => {
  test("every bg-c* palette class used in src/ is declared in @theme inline", () => {
    const css = fs.readFileSync(path.join(DASHBOARD_DIR, "src/index.css"), "utf-8");
    const srcFiles = fs
      .readdirSync(path.join(DASHBOARD_DIR, "src"), { recursive: true })
      .map(String)
      .filter((f) => f.endsWith(".tsx") || f.endsWith(".ts"));

    const usedPalette = new Set<string>();
    for (const rel of srcFiles) {
      const text = fs.readFileSync(path.join(DASHBOARD_DIR, "src", rel), "utf-8");
      for (const m of text.matchAll(/\b(?:bg|text|border)-(c[1-6])\b/g)) {
        usedPalette.add(m[1]);
      }
    }
    for (const token of usedPalette) {
      expect(css).toContain(`--color-${token}:`);
    }

    const distAssets = path.join(DASHBOARD_DIR, "dist/assets");
    if (fs.existsSync(distAssets)) {
      const bundleCss = fs
        .readdirSync(distAssets)
        .filter((f) => f.endsWith(".css"))
        .map((f) => fs.readFileSync(path.join(distAssets, f), "utf-8"))
        .join("\n");
      for (const token of usedPalette) {
        expect(bundleCss).toContain(`.bg-${token}{`);
      }
    }
  });

  test("all dashboard dependencies are pinned to exact versions", () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(DASHBOARD_DIR, "package.json"), "utf-8"));
    for (const group of [pkg.dependencies ?? {}, pkg.devDependencies ?? {}]) {
      for (const [name, ver] of Object.entries<string>(group)) {
        expect(ver.startsWith("^") || ver.startsWith("~")).toBe(false);
        expect(ver.length, `Missing version for ${name}`).toBeGreaterThan(0);
      }
    }
  });

  test("scrollbars are themed, and command lines and the tab bar never show one", () => {
    const read = (rel: string) => fs.readFileSync(path.join(DASHBOARD_DIR, "src", rel), "utf-8");
    const css = read("index.css");
    expect(css).toMatch(/scrollbar-width:\s*thin/);
    expect(css).toMatch(/\.no-scrollbar\s*\{\s*scrollbar-width:\s*none/);

    // Every element that scrolls sideways and sits in the sticky tab bar must hide its bar
    // and must not be able to scroll vertically.
    const nav = read("App.tsx").match(/<nav\s+className="([^"]+)"/)?.[1] ?? "";
    expect(nav).toContain("no-scrollbar");
    expect(nav).toContain("overflow-y-hidden");

    // Shell commands wrap instead of scrolling.
    for (const file of ["components/LessonRunner.tsx", "components/NewRunModal.tsx"]) {
      const src = read(file);
      for (const m of src.matchAll(/className="([^"]*)"[^>]*>\s*\{(command|commandPreview)\}/g)) {
        expect(m[1], `${file} command line`).not.toContain("overflow-x-auto");
        expect(m[1], `${file} command line`).not.toContain("whitespace-nowrap");
      }
    }
  });

  test("nothing is reachable by hover alone, so it all works on touch screens", () => {
    const srcDir = path.join(DASHBOARD_DIR, "src");
    const files = fs
      .readdirSync(srcDir, { recursive: true })
      .map(String)
      .filter((f) => f.endsWith(".tsx") && !f.startsWith(`components${path.sep}ui`));
    for (const file of files) {
      const src = fs.readFileSync(path.join(srcDir, file), "utf-8");
      // Every Radix tooltip must also open on tap.
      const roots = src.match(/<TooltipPrimitive\.Root[^>]*>/g) ?? [];
      for (const root of roots) {
        expect(root, `${file}: tooltip must use useTapTooltip`).toContain("open={tip.open}");
      }
      // Anything hidden until its row is hovered must be shown when the device cannot hover.
      for (const m of src.matchAll(/className="([^"]*\bopacity-0\b[^"]*group-hover:opacity-100[^"]*)"/g)) {
        const alwaysHiddenBelowXl = /\bhidden\b/.test(m[1]) && /\bxl:/.test(m[1]);
        if (alwaysHiddenBelowXl) continue;
        expect(m[1], `${file}: hover-revealed control`).toContain("[@media(hover:none)]:opacity-100");
      }
    }
  });
});

// 3. Lesson Markdown, KaTeX, Check-yourself numbering, ASCII -100, and hygiene properties
describe("lesson rendering & docs hygiene properties", () => {
  const lessonFiles = fs
    .readdirSync(DOCS_DIR)
    .filter((f) => f.startsWith("lesson-") && f.endsWith(".md"))
    .sort();

  test("all lessons render with zero KaTeX errors and single numbered Check yourself list", () => {
    expect(lessonFiles.length).toBeGreaterThanOrEqual(12);
    for (const file of lessonFiles) {
      const md = fs.readFileSync(path.join(DOCS_DIR, file), "utf-8");

      // No single-line $$...$$ (remark-math@6 treats single-line $$ as inline instead of display)
      const outsideFences = md.replace(/```[\s\S]*?```/g, "");
      const singleLineDisplay = outsideFences.match(/^\$\$.+\$\$$/gm) ?? [];
      expect(singleLineDisplay, `Single-line $$ in ${file}`).toEqual([]);

      // No Unicode minus inside inline code spans (breaks copy-paste)
      const badMinus = outsideFences.match(/`[^`]*−[^`]*`/g) ?? [];
      expect(badMinus, `Unicode minus inside code span in ${file}`).toEqual([]);

      const html = renderToStaticMarkup(
        React.createElement(
          Markdown,
          {
            remarkPlugins: [remarkGfm, remarkMath],
            rehypePlugins: [rehypeRaw, rehypeKatex],
          },
          md,
        ),
      );
      expect(html.includes("katex-error"), `KaTeX error in ${file}`).toBe(false);

      const checkIdx = html.indexOf("Check yourself");
      if (checkIdx !== -1) {
        const tail = html.slice(checkIdx);
        const olCount = (tail.match(/<ol>/g) ?? []).length;
        const detailsCount = (tail.match(/<details>/g) ?? []).length;
        expect(olCount, `Split <ol> in Check yourself (${file})`).toBe(1);
        expect(detailsCount, `Expected 3 <details> in Check yourself (${file})`).toBe(3);
      }
    }
  });

  test("README and seed_demo contain no fake checkpoint saves or Unicode -100 code spans", () => {
    const readme = fs.readFileSync(path.join(REPO_ROOT, "README.md"), "utf-8");
    const seed = fs.readFileSync(path.join(REPO_ROOT, "scripts/seed_demo.py"), "utf-8");
    expect(readme).not.toContain("checkpoint saved");
    expect(seed).not.toContain("ckpt saved");
    expect(readme.match(/`[^`]*−100[^`]*`/g)).toBeNull();
  });

  test("glossary stripMd never strips underscores from code identifiers", () => {
    const docsViewer = fs.readFileSync(
      path.join(DASHBOARD_DIR, "src/components/DocsViewer.tsx"),
      "utf-8",
    );
    // Regression guard: stripMd must strip [`*~] only, never _
    expect(docsViewer).toContain("replace(/[`*~]/g");
    expect(docsViewer).not.toContain("replace(/[`*_~]/g");
  });
});

// 4. Run selection survives a reload
describe("run selection properties", () => {
  const run = (id: string, type: string) => ({ meta: { id, type } }) as unknown as RunSummary;
  const runs = [run("a", "rlvr"), run("b", "pretrain"), run("c", "pretrain"), run("d", "sft")];

  test("a saved selection is restored in order, minus runs that no longer exist", () => {
    for (const saved of [["a"], ["d", "a"], ["c", "b", "a", "d"], ["gone", "d"], ["a", "gone"]]) {
      const expected = saved.filter((id) => id !== "gone");
      expect(initialSelection(runs, JSON.stringify(saved))).toEqual(expected);
    }
  });

  test("with nothing usable saved, the default is two pretraining runs, else any two", () => {
    for (const saved of [null, "[]", '["gone"]', "not json", '{"a":1}', "7"]) {
      expect(initialSelection(runs, saved)).toEqual(["b", "c"]);
      expect(initialSelection(runs.slice(0, 2), saved)).toEqual(["a", "b"]);
      expect(initialSelection([], saved)).toEqual([]);
    }
  });
});

describe("host memory properties", () => {
  const vmStat = (pageSize: number, pages: Record<string, number>) =>
    [
      `Mach Virtual Memory Statistics: (page size of ${pageSize} bytes)`,
      ...Object.entries(pages).map(([label, n]) => `${label}:${" ".repeat(20)}${n}.`),
      '"Translation faults":                      734054427.',
    ].join("\n");

  test("macOS used memory is app + wired + compressed, and file cache never counts", () => {
    let seed = 12345;
    const rand = (max: number) => {
      seed = (seed * 1103515245 + 12345) % 2147483648;
      return seed % max;
    };
    for (let i = 0; i < 200; i++) {
      const pageSize = [4096, 16384][rand(2)];
      const anonymous = rand(5_000_000);
      const pages = {
        "Pages free": rand(1_000_000),
        "Pages inactive": rand(5_000_000),
        "Pages wired down": rand(1_000_000),
        "Pages purgeable": rand(anonymous + 1),
        "File-backed pages": rand(5_000_000),
        "Anonymous pages": anonymous,
        "Pages stored in compressor": rand(1_000_000),
        "Pages occupied by compressor": rand(200_000),
      };
      const expected =
        anonymous -
        pages["Pages purgeable"] +
        pages["Pages wired down"] +
        pages["Pages occupied by compressor"];
      const totalBytes = (expected + pages["File-backed pages"] + pages["Pages free"]) * pageSize;
      expect(macUsedBytes(vmStat(pageSize, pages), totalBytes)).toBe(expected * pageSize);
      // Growing the file cache or shrinking free memory must not change "used".
      const cached = {
        ...pages,
        "File-backed pages": 9_999_999,
        "Pages inactive": 9_999_999,
        "Pages free": 0,
      };
      expect(macUsedBytes(vmStat(pageSize, cached), totalBytes)).toBe(expected * pageSize);
      // A total smaller than the page counts imply must clamp, never exceed it.
      expect(macUsedBytes(vmStat(pageSize, pages), 1024)).toBeLessThanOrEqual(1024);
    }
  });

  test("unparseable vm_stat output returns null so the caller keeps its fallback", () => {
    const partial = vmStat(16384, { "Anonymous pages": 1, "Pages wired down": 2 });
    for (const text of ["", "garbage", "Anonymous pages: 10.", partial]) {
      expect(macUsedBytes(text, 1e9)).toBeNull();
    }
  });
});
