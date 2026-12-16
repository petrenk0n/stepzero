"""Minimal local JSONL run monitor with optional W&B mirroring."""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


class Monitor:
    """Append-only local JSONL logger for training metrics, samples, and RL rollouts."""

    def __init__(
        self,
        name: str,
        config: Any | None = None,
        runs_dir: str | Path = "runs",
        tags: list[str] | None = None,
        run_type: str = "pretrain",
        wandb_project: str | None = None,
    ) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in name.lower()).strip("-")
        self.run_id = f"{ts}_{slug or 'run'}"
        self.run_dir = Path(runs_dir) / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.samples_path = self.run_dir / "samples.jsonl"
        self.log_path = self.run_dir / "train.log"
        self.meta_path = self.run_dir / "run.json"
        self.config_path = self.run_dir / "config.json"

        self.start_time = time.time()
        try:
            git = ["git", "rev-parse", "--short", "HEAD"]
            sha = subprocess.check_output(git, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:  # not a git checkout, or git is not installed
            sha = ""
        self._meta = {
            "id": self.run_id,
            "name": name,
            "type": run_type,
            "status": "running",
            "tags": tags or [],
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "git_sha": sha or None,
            "pid": os.getpid(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self._write_json(self.meta_path, self._meta)
        self._write_json(self.config_path, _to_jsonable(config or {}))

        self._metrics_fp = self.metrics_path.open("a", encoding="utf-8")
        self._samples_fp = self.samples_path.open("a", encoding="utf-8")
        self._log_fp = self.log_path.open("a", encoding="utf-8")

        self._wandb = None
        if wandb_project:
            import wandb

            self._wandb = wandb.init(
                project=wandb_project,
                name=name,
                config=_to_jsonable(config or {}),
                tags=tags or [],
            )

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    def _touch_meta(self, status: str | None = None) -> None:
        if status is not None:
            self._meta["status"] = status
        self._meta["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._write_json(self.meta_path, self._meta)

    def log(self, step: int, metrics: dict[str, float | int], tokens: int | None = None) -> None:
        record: dict[str, Any] = {
            "step": int(step),
            "wall_time": round(time.time() - self.start_time, 3),
            "ts": time.time(),
            **{k: float(v) for k, v in metrics.items()},
        }
        if tokens is not None:
            record["tokens"] = int(tokens)
        self._metrics_fp.write(json.dumps(record) + "\n")
        self._metrics_fp.flush()
        self._touch_meta()

        if self._wandb is not None:
            self._wandb.log(metrics, step=step)

    def log_sample(
        self,
        step: int,
        prompt: str,
        completion: str,
        *,
        reward: float | None = None,
        kl: float | None = None,
        advantage: float | None = None,
        turns: list[dict[str, Any]] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        record: dict[str, Any] = {
            "step": int(step),
            "ts": time.time(),
            "prompt": prompt,
            "completion": completion,
        }
        if reward is not None:
            record["reward"] = float(reward)
        if kl is not None:
            record["kl"] = float(kl)
        if advantage is not None:
            record["advantage"] = float(advantage)
        if turns is not None:
            record["turns"] = turns
        if meta is not None:
            record["meta"] = _to_jsonable(meta)

        self._samples_fp.write(json.dumps(record) + "\n")
        self._samples_fp.flush()

    def log_text(self, line: str) -> None:
        """Append a line to train.log and print it."""
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        self._log_fp.write(f"[{ts}] {line}\n")
        self._log_fp.flush()
        print(line, flush=True)

    def finish(self, status: str = "completed") -> None:
        self._touch_meta(status=status)
        self._metrics_fp.close()
        self._samples_fp.close()
        self._log_fp.close()
        if self._wandb is not None:
            self._wandb.finish()

    def __enter__(self) -> "Monitor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finish(status="failed" if exc_type is not None else "completed")
