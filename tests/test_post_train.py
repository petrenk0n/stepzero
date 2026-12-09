"""Tests for Milestone 4 (Part 1): SFT -100 loss masking, LoRA, and DPO."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from lab.model import Transformer
from lab.post_train import (
    ByteChatTokenizer,
    LoRALinear,
    apply_lora,
    build_preference_dataset,
    build_sft_dataset,
    dpo_loss,
    merge_lora,
    pad_sft_batch,
    post_train_model_config,
    sequence_logprobs,
)


def test_sft_loss_masking_ignores_prompt_and_tool_tokens() -> None:
    tok = ByteChatTokenizer()
    train, _ = build_sft_dataset(n_train=4, n_val=2, seed=7)
    turns = train[0]["turns"]

    x_masked, y_masked = tok.encode_conversation(turns, mask_non_assistant=True)
    x_unmasked, y_unmasked = tok.encode_conversation(turns, mask_non_assistant=False)

    assert x_masked == x_unmasked
    assert any(t == -100 for t in y_masked)
    assert all(t != -100 for t in y_unmasked)

    # Verify loss on masked sequence equals manual cross-entropy over assistant positions only
    cfg = post_train_model_config(seq_len=384)
    model = Transformer(cfg)
    xs, ys = pad_sft_batch([(x_masked, y_masked)], max_len=384, device=torch.device("cpu"))
    logits, loss = model(xs, ys)
    assert loss is not None

    keep = ys[0] != -100
    manual_loss = F.cross_entropy(logits[0, keep], ys[0, keep])
    assert torch.allclose(loss, manual_loss, atol=1e-5)


def test_lora_zero_init_isolation_and_merge_equivalence() -> None:
    torch.manual_seed(0)
    cfg = post_train_model_config(seq_len=64)
    model = Transformer(cfg)
    model.eval()
    x = torch.randint(0, cfg.vocab_size, (2, 24))

    with torch.no_grad():
        base_logits, _ = model(x)

    trainable, total_base = apply_lora(model, rank=4, alpha=8.0)
    assert 0 < trainable < total_base * 0.25

    # Only lora_A and lora_B should require grad
    for name, p in model.named_parameters():
        if "lora_" in name:
            assert p.requires_grad
        else:
            assert not p.requires_grad

    # Step 0: B is zero-initialized, so output matches base model exactly
    with torch.no_grad():
        lora_init_logits, _ = model(x)
    assert torch.allclose(base_logits, lora_init_logits, atol=1e-6)

    # After modifying lora_B, merging must reproduce the exact LoRA forward pass
    for m in model.modules():
        if isinstance(m, LoRALinear):
            with torch.no_grad():
                m.lora_B.normal_(0.0, 0.05)

    with torch.no_grad():
        before_merge, _ = model(x)
    merge_lora(model)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    with torch.no_grad():
        after_merge, _ = model(x)
    assert torch.allclose(before_merge, after_merge, atol=1e-5)


def test_dpo_loss_math_and_sequence_logprobs() -> None:
    # Equal policy and reference log-probs => logit = 0 => loss = ln(2), margin = 0
    zero = torch.tensor([-12.0, -8.5])
    stats0 = dpo_loss(zero, zero, zero, zero, beta=0.1)
    assert math.isclose(stats0.loss.item(), math.log(2.0), rel_tol=1e-5)
    assert math.isclose(stats0.margin.item(), 0.0, abs_tol=1e-6)

    # Raising chosen log-prob relative to reference must lower loss and raise margin
    better = dpo_loss(
        policy_chosen_logps=torch.tensor([-6.0, -5.0]),
        policy_rejected_logps=torch.tensor([-14.0, -12.0]),
        ref_chosen_logps=torch.tensor([-10.0, -10.0]),
        ref_rejected_logps=torch.tensor([-10.0, -10.0]),
        beta=0.2,
    )
    assert better.loss.item() < math.log(2.0)
    assert better.margin.item() > 0.0
    assert math.isclose(better.accuracy.item(), 1.0, abs_tol=1e-6)

    # sequence_logprobs ignores -100 positions cleanly & train/val topics are strictly disjoint
    tok = ByteChatTokenizer()
    train_pairs, val_pairs = build_preference_dataset(n_train=20, n_val=12, seed=1)
    assert {p["term"] for p in train_pairs}.isdisjoint({p["term"] for p in val_pairs})
    assert {p["prompt"] for p in train_pairs}.isdisjoint({p["prompt"] for p in val_pairs})
    assert {p["chosen"] for p in train_pairs}.isdisjoint({p["chosen"] for p in val_pairs})
    inp, tgt = tok.encode_conversation(
        [{"role": "user", "content": train_pairs[0]["prompt"]}, {"role": "assistant", "content": train_pairs[0]["chosen"]}],
        mask_non_assistant=True,
    )
    cfg = post_train_model_config(seq_len=256)
    model = Transformer(cfg)
    xs, ys = pad_sft_batch([(inp, tgt)], max_len=256, device=torch.device("cpu"))
    sum_logp, counts = sequence_logprobs(model, xs, ys)
    assert sum_logp.shape == (1,)
    assert counts.item() == sum(1 for t in tgt if t != -100)
    assert sum_logp.item() < 0.0
    assert better.log_ratio_drift.item() > 0.0
