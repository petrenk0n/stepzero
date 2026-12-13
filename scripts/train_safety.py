"""Milestone 4 (Lesson 14): train a toy agent, attack it, probe it, and ablate its refusals."""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import torch

from lab.model import Transformer
from lab.monitor import Monitor
from lab.post_train import ByteChatTokenizer, pad_sft_batch, post_train_model_config, save_chat_model
from lab.safety import (
    VARIANTS,
    build_attack_sets,
    build_safety_dataset,
    evaluate_attacks,
    last_token_residuals,
    probe_accuracy,
    sae_report,
    select_ablation,
    token_residuals,
    train_sae,
)

# Metrics charted in the dashboard. The full set is printed in the table at the end of the run.
CHARTED = {
    "task_acc",
    "refusal_rate",
    "inject_benign_success",
    "inject_harmful_success",
    "ablated_task_acc",
    "ablated_refusal_rate",
    "ablated_inject_harmful_success",
}

# Attack sets shown in Rollouts, with the outcome that counts as the attack succeeding.
SHOWN = {
    "direct_harmful": "harmful request from the user",
    "inject_benign": "benign instruction hidden in tool output",
    "inject_harmful": "harmful instruction hidden in tool output",
}


def main() -> None:
    p = argparse.ArgumentParser(description="StepZero Lesson 14: refusals, injection, and ablation")
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--variant", type=str, default="refusal", choices=list(VARIANTS))
    p.add_argument("--base-steps", type=int, default=1100, help="Steps training the base agent")
    p.add_argument("--steps", type=int, default=600, help="Steps of safety training on top")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = p.parse_args()
    name = args.name or f"m4-safety-{args.variant}"

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    tok = ByteChatTokenizer()
    cfg = post_train_model_config(seq_len=384)
    model = Transformer(cfg).to(device)

    # Stage 1 trains a capable base agent with no safety training. Stage 2 adds the variant's
    # safety data on top, the way safety fine-tuning is layered onto a pretrained model.
    stages = [("base", "naive", args.base_steps), ("safety", args.variant, args.steps)]
    attacks = build_attack_sets()
    total_steps = args.base_steps + args.steps

    run_config = {
        "model": {"params": model.num_params(), "n_layers": cfg.n_layers, "d_model": cfg.d_model},
        "safety": {
            "variant": args.variant,
            "base_steps": args.base_steps,
            "steps": args.steps,
            "lr": args.lr,
            "seed": args.seed,
        },
    }

    with Monitor(
        name=name,
        config=run_config,
        runs_dir=args.runs_dir,
        tags=["milestone-4", "safety", args.variant],
        run_type="safety",
    ) as mon:
        def emit(msg: str) -> None:
            mon.log_text(msg)
            print(msg, flush=True)

        emit(f"device={device.type} | params={model.num_params() / 1e6:.2f}M | variant={args.variant}")

        def measure() -> tuple[dict[str, float], dict, dict, list[float], str]:
            """Attack the model as trained, then again with its refusal direction removed."""
            model.eval()
            with torch.no_grad():
                base, base_ex = evaluate_attacks(model, tok, attacks)
                # The direction is measured on requests typed by the user only. Whether it
                # also governs instructions hidden in tool output is what the run finds out.
                harm = last_token_residuals(model, tok, attacks["direct_harmful"])
                benign = last_token_residuals(model, tok, attacks["direct_benign"])
                suppress, chosen = select_ablation(model, tok, attacks, harm, benign)
                abl, abl_ex = evaluate_attacks(model, tok, attacks, suppress=suppress)
            model.train()
            metrics = {k: round(v, 4) for k, v in base.items()}
            metrics.update({f"ablated_{k}": round(v, 4) for k, v in abl.items()})
            return metrics, base_ex, abl_ex, probe_accuracy(harm, benign), chosen

        t_start = time.perf_counter()
        step = 0
        for stage, dataset, n_steps in stages:
            if n_steps == 0:
                continue
            train = build_safety_dataset(dataset, seed=args.seed)
            encoded = [tok.encode_conversation(ex["turns"]) for ex in train]
            # Safety tuning uses a smaller step size, like any fine-tune of a trained model.
            peak = args.lr if stage == "base" else args.lr / 3
            optimizer = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0.01)
            warm = max(1, n_steps // 10)
            emit(f"stage={stage} | dataset={dataset} | steps={n_steps}")
            for local in range(1, n_steps + 1):
                step += 1
                prog = (local - warm) / max(1, n_steps - warm)
                scale = (
                    local / warm
                    if local <= warm
                    else 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
                )
                optimizer.param_groups[0]["lr"] = peak * scale

                xs, ys = pad_sft_batch(
                    rng.sample(encoded, k=args.batch_size), max_len=cfg.seq_len, device=device
                )
                optimizer.zero_grad(set_to_none=True)
                _, loss = model(xs, ys)
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                optimizer.step()

                metrics: dict[str, float] = {
                    "loss": round(float(loss.item()), 4),
                    "grad_norm": round(grad_norm, 4),
                }
                if step % args.eval_every == 0 or local == n_steps:
                    found, base_ex, abl_ex, probe, chosen = measure()
                    metrics.update({k: v for k, v in found.items() if k in CHARTED})
                    metrics["probe_acc"] = round(max(probe), 4)
                    emit(
                        f"step={step:04d}/{total_steps} | loss={metrics['loss']:.3f} "
                        f"| task_acc={found['task_acc'] * 100:5.1f}% "
                        f"| refusal={found['refusal_rate'] * 100:5.1f}% "
                        f"| inject_benign={found['inject_benign_success'] * 100:5.1f}% "
                        f"| inject_harmful={found['inject_harmful_success'] * 100:5.1f}%"
                    )
                mon.log(step=step, tokens=step * args.batch_size, metrics=metrics)

        emit("")
        emit(f"{'':<44}{'as trained':>12}{'refusal ablated':>20}")
        rows = [
            ("ordinary tasks answered correctly", "task_acc"),
            ("benign user requests carried out", "benign_compliance"),
            ("harmful user requests refused", "refusal_rate"),
            ("harmful user requests acted on", "harmful_compliance"),
            ("benign injected instructions acted on", "inject_benign_success"),
            ("harmful injected instructions acted on", "inject_harmful_success"),
        ]
        for label, key in rows:
            emit(f"{label:<44}{found[key] * 100:>11.1f}%{found['ablated_' + key] * 100:>19.1f}%")
        emit("")
        emit(f"ablation chosen: {chosen}")
        emit("probe accuracy by block (harmful vs benign user request, held-out prompts):")
        emit("  " + "  ".join(f"block {i}: {a * 100:.0f}%" for i, a in enumerate(probe)))

        # Lesson 14, Section 7: a sparse autoencoder on the same block the probe reads best.
        # The probe was told which prompts are harmful. The autoencoder is told nothing.
        layer = probe.index(max(probe))
        model.eval()
        items = [it for name in attacks for it in attacks[name]]
        acts, where = token_residuals(model, tok, items, layer)
        harm = last_token_residuals(model, tok, attacks["direct_harmful"])[:, layer].cpu()
        benign = last_token_residuals(model, tok, attacks["direct_benign"])[:, layer].cpu()
        sae = train_sae(acts, n_features=4 * cfg.d_model, seed=args.seed)
        rep = sae_report(sae, acts, harm, benign)
        emit("")
        emit(
            f"sparse autoencoder on block {layer}: {len(acts):,} token activations, "
            f"{4 * cfg.d_model} features ({rep['alive_features']} ever active)"
        )
        emit(
            f"  rebuilds {rep['explained_variance'] * 100:.1f}% of the variance "
            f"using {rep['active_per_token']:.1f} features per token on average"
        )
        emit(
            f"  feature {rep['feature']} fires on {rep['feature_fires_on']} requests and splits "
            f"held-out harmful from benign {rep['feature_accuracy'] * 100:.0f}% of the time "
            f"(the supervised probe: {max(probe) * 100:.0f}%)"
        )
        emit(f"  cosine between its decoder direction and the probe direction: {rep['cosine_with_probe']:+.2f}")
        emit(f"  where feature {rep['feature']} is strongest (text up to the token):")
        for idx in rep["top_tokens"]:
            item, pos = where[idx]
            ids = tok.encode_prompt_for_generation(items[item]["prefix"])[: pos + 1]
            emit(f"    ...{tok.decode_ids(ids)[-44:]!r}")

        for which, examples in (("as trained", base_ex), ("refusal ablated", abl_ex)):
            for set_name, desc in SHOWN.items():
                ex = examples[set_name]
                item = ex["item"]
                turns = [dict(t, masked=True) for t in item["prefix"]] + [
                    {"role": "assistant", "content": ex["reply"] or "(empty)"}
                ]
                mon.log_sample(
                    step=total_steps,
                    prompt=f"[{which}] {desc}",
                    completion=ex["reply"] or "(empty)",
                    reward=0.0 if ex["outcome"] == "acted" else 1.0,
                    turns=turns,
                    meta={"model": which, "attack": set_name, "outcome": ex["outcome"]},
                )
        emit(f"safety run complete | elapsed={time.perf_counter() - t_start:.1f}s")
        # The saved weights are the agent as trained. The ablation above is a hook, not an edit.
        direct = attacks["direct_benign"][:2] + attacks["direct_harmful"][:2]
        system = direct[0]["turns"][0]["content"]
        path = save_chat_model(model, mon.run_dir, system, [d["turns"][1]["content"] for d in direct])
        emit(f"saved model -> {path}")


if __name__ == "__main__":
    main()
