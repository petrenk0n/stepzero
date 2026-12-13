"""Milestone 1 unit tests: shapes, causality, RoPE, GQA, KV cache equivalence, and grads."""

from __future__ import annotations

import torch

from lab.model import KVCache, MLACache, ModelConfig, RMSNorm, Transformer, apply_rope, precompute_rope


def _tiny_cfg(**overrides) -> ModelConfig:
    defaults = dict(
        vocab_size=256,
        seq_len=64,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        qk_norm=True,
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)


def test_rmsnorm_unit_rms() -> None:
    norm = RMSNorm(32)
    x = torch.randn(2, 5, 32) * 7.0
    y = norm(x)
    rms = y.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=1e-4)


def test_rope_relative_inner_product() -> None:
    """RoPE inner product <R_m q, R_n k> must depend only on relative offset (m - n)."""
    cos, sin = precompute_rope(32, head_dim=16)
    q = torch.randn(1, 1, 1, 16)
    k = torch.randn(1, 1, 1, 16)

    q_5 = apply_rope(q, cos[5:6], sin[5:6])
    k_2 = apply_rope(k, cos[2:3], sin[2:3])
    dot_a = (q_5 * k_2).sum()

    q_15 = apply_rope(q, cos[15:16], sin[15:16])
    k_12 = apply_rope(k, cos[12:13], sin[12:13])
    dot_b = (q_15 * k_12).sum()

    torch.testing.assert_close(dot_a, dot_b, atol=1e-5, rtol=1e-5)


def test_strict_causality() -> None:
    """Changing future tokens must not alter logits at earlier positions."""
    torch.manual_seed(0)
    model = Transformer(_tiny_cfg()).eval()
    x1 = torch.randint(0, 256, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 1) % 256

    with torch.no_grad():
        y1, _ = model(x1)
        y2, _ = model(x2)

    torch.testing.assert_close(y1[:, :8, :], y2[:, :8, :], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(y1[:, 8:, :], y2[:, 8:, :])


def test_kv_cache_matches_full_forward() -> None:
    """Prefill + token-by-token decode with KVCache must match full forward pass."""
    torch.manual_seed(42)
    cfg = _tiny_cfg()
    model = Transformer(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 18))

    with torch.no_grad():
        full_logits, _ = model(tokens)

        cache = KVCache(
            n_layers=cfg.n_layers,
            batch_size=2,
            n_kv_heads=cfg.n_kv_heads,
            max_seq_len=cfg.seq_len,
            head_dim=cfg.head_dim,
            device=tokens.device,
            dtype=torch.float32,
        )
        # Prefill first 10 tokens
        prefill_logits, _ = model(tokens[:, :10], kv_cache=cache)
        torch.testing.assert_close(prefill_logits, full_logits[:, :10, :], atol=1e-5, rtol=1e-5)

        # Decode remaining 8 tokens one by one
        for pos in range(10, 18):
            step_logits, _ = model(tokens[:, pos : pos + 1], kv_cache=cache)
            torch.testing.assert_close(
                step_logits, full_logits[:, pos : pos + 1, :], atol=1e-5, rtol=1e-5
            )


def test_loss_masking_and_backward() -> None:
    """Verify -100 target masking and non-zero gradients across all parameters."""
    torch.manual_seed(7)
    cfg = _tiny_cfg()
    model = Transformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    y[:, :4] = -100  # masked prompt tokens

    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"


def test_generate_smoke() -> None:
    torch.manual_seed(1)
    cfg = _tiny_cfg()
    model = Transformer(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 6))
    out = model.generate(prompt, max_new_tokens=10, temperature=0.0)
    assert out.shape == (1, 16)
    torch.testing.assert_close(out[:, :6], prompt)


def test_moe_active_params_and_backward() -> None:
    """Sparse MoE must have fewer active params than total params, finite aux loss, and valid grads."""
    torch.manual_seed(11)
    cfg = _tiny_cfg(n_experts=4, top_k=2, d_ff_expert=64, aux_loss_coef=0.01)
    model = Transformer(cfg)
    assert model.active_params() < model.num_params()

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    assert model.last_aux_loss is not None and model.last_aux_loss.item() > 0.5
    loss.backward()

    for name, p in model.named_parameters():
        if "router" in name or "tok_emb" in name or "norm" in name:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"


def test_moe_top1_router_receives_task_gradient() -> None:
    """With top_k=1 and aux_loss_coef=0, router must still get non-zero gradient from task loss."""
    torch.manual_seed(13)
    cfg = _tiny_cfg(n_experts=4, top_k=1, d_ff_expert=64, aux_loss_coef=0.0)
    model = Transformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    _, loss = model(x, targets=y)
    assert loss is not None
    loss.backward()

    router_grads = [
        p.grad.abs().sum().item()
        for name, p in model.named_parameters()
        if "router" in name and p.grad is not None
    ]
    assert router_grads and all(g > 0.0 for g in router_grads)


def test_mla_causality_and_cache_equivalence() -> None:
    """MLA must be strictly causal and MLACache prefill+decode must match full forward pass."""
    torch.manual_seed(19)
    cfg = _tiny_cfg(attn_type="mla", kv_lora_rank=24, rope_head_dim=8)
    model = Transformer(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 16))

    with torch.no_grad():
        # Strict causality check
        tokens2 = tokens.clone()
        tokens2[:, 8:] = (tokens2[:, 8:] + 1) % cfg.vocab_size
        y1, _ = model(tokens)
        y2, _ = model(tokens2)
        torch.testing.assert_close(y1[:, :8, :], y2[:, :8, :], atol=1e-5, rtol=1e-5)
        assert not torch.allclose(y1[:, 8:, :], y2[:, 8:, :])

        # Exact MLACache prefill + decode equivalence
        cache = MLACache(
            n_layers=cfg.n_layers,
            batch_size=2,
            max_seq_len=cfg.seq_len,
            kv_lora_rank=cfg.kv_lora_rank,
            rope_head_dim=cfg.rope_head_dim,
            device=tokens.device,
            dtype=torch.float32,
        )
        prefill_logits, _ = model(tokens[:, :9], kv_cache=cache)
        torch.testing.assert_close(prefill_logits, y1[:, :9, :], atol=1e-4, rtol=1e-4)
        for pos in range(9, 16):
            step_logits, _ = model(tokens[:, pos : pos + 1], kv_cache=cache)
            torch.testing.assert_close(step_logits, y1[:, pos : pos + 1, :], atol=1e-4, rtol=1e-4)

    # Also check MLA generate smoke
    out = model.generate(tokens[:1, :6], max_new_tokens=6, temperature=0.0)
    assert out.shape == (1, 12)


# Milestone 6: local attention, looped depth, and multi-stream residuals

ARCH_VARIANTS = [
    dict(local_window=4, global_every=2),
    dict(n_layers=4, n_loops=3),
    dict(n_streams=4),
    dict(n_layers=4, local_window=4, global_every=2, n_loops=2, n_streams=2),
]


def _trained_like(cfg: ModelConfig) -> Transformer:
    """A model whose loop gates and stream mixers are away from their neutral starting values."""
    torch.manual_seed(1)
    model = Transformer(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "mix_" in name or name == "loop_gate":
                p.add_(torch.randn_like(p))
    return model


def test_new_architecture_options_keep_causality_and_cache_equivalence() -> None:
    for overrides in ARCH_VARIANTS:
        cfg = _tiny_cfg(**overrides)
        model = _trained_like(cfg)
        tokens = torch.randint(0, cfg.vocab_size, (2, 18))
        changed = tokens.clone()
        changed[:, 9:] = (changed[:, 9:] + 1) % cfg.vocab_size

        with torch.no_grad():
            full, _ = model(tokens)
            other, _ = model(changed)
            torch.testing.assert_close(full[:, :9], other[:, :9], atol=1e-5, rtol=1e-5)

            cache = KVCache(
                n_layers=len(cfg.layer_schedule),
                batch_size=2,
                n_kv_heads=cfg.n_kv_heads,
                max_seq_len=cfg.seq_len,
                head_dim=cfg.head_dim,
                device=tokens.device,
                dtype=torch.float32,
            )
            prefill, _ = model(tokens[:, :10], kv_cache=cache)
            torch.testing.assert_close(prefill, full[:, :10], atol=1e-4, rtol=1e-4)
            for pos in range(10, 18):
                step, _ = model(tokens[:, pos : pos + 1], kv_cache=cache)
                torch.testing.assert_close(step, full[:, pos : pos + 1], atol=1e-4, rtol=1e-4)


def test_local_layer_ignores_tokens_outside_its_window() -> None:
    torch.manual_seed(0)
    window = 5
    cfg = _tiny_cfg(n_layers=1, local_window=window, global_every=100)
    model = Transformer(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, 20))
    changed = tokens.clone()
    changed[:, 0] = (changed[:, 0] + 1) % cfg.vocab_size

    with torch.no_grad():
        a, _ = model(tokens)
        b, _ = model(changed)
    # Position p sees tokens p-window+1 .. p, so token 0 reaches positions 0 .. window-1 only
    assert not torch.allclose(a[:, :window], b[:, :window])
    torch.testing.assert_close(a[:, window:], b[:, window:], atol=1e-5, rtol=1e-5)


def test_local_and_global_layer_pattern() -> None:
    cfg = _tiny_cfg(n_layers=6, local_window=8, global_every=3)
    assert [cfg.is_local(i) for i in range(6)] == [True, True, False, True, True, False]
    assert not any(_tiny_cfg(n_layers=6).is_local(i) for i in range(6))


def test_looped_and_multi_stream_models_start_as_the_plain_model() -> None:
    """With the same weights, a fresh loop gate or stream mixer leaves the function unchanged."""
    torch.manual_seed(0)
    base_cfg = _tiny_cfg(n_layers=4)
    base = Transformer(base_cfg).eval()
    tokens = torch.randint(0, base_cfg.vocab_size, (2, 12))
    with torch.no_grad():
        expected, _ = base(tokens)
        for overrides in (dict(n_loops=3), dict(n_streams=4)):
            variant = Transformer(_tiny_cfg(n_layers=4, **overrides)).eval()
            variant.load_state_dict(base.state_dict(), strict=False)
            got, _ = variant(tokens)
            torch.testing.assert_close(got, expected, atol=1e-4, rtol=1e-4)


def test_looping_adds_layer_applications_but_no_parameters() -> None:
    plain = Transformer(_tiny_cfg(n_layers=8))
    looped = Transformer(_tiny_cfg(n_layers=8, n_loops=3))
    assert looped.cfg.layer_schedule == [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]
    assert looped.num_params() == plain.num_params() + 2  # the two loop gates
    assert looped.flops_per_token() > plain.flops_per_token()


def test_stream_mixing_matrix_is_doubly_stochastic() -> None:
    model = _trained_like(_tiny_cfg(n_streams=4))
    for block in model.blocks:
        for mix in (block.mix_attn, block.mix_mlp):
            pre, post, res = mix.weights()
            # 20 Sinkhorn steps end on a row normalization, so columns are only close to 1
            torch.testing.assert_close(res.sum(dim=0), torch.ones(4), atol=2e-2, rtol=0)
            torch.testing.assert_close(res.sum(dim=1), torch.ones(4), atol=1e-4, rtol=0)
            assert (res >= 0).all() and (pre > 0).all() and (post > 0).all()


def test_new_architecture_options_train_and_generate() -> None:
    from lab.optim import GATE_LR_MULT, build_optimizers

    cfg = _tiny_cfg(n_layers=4, local_window=4, global_every=2, n_loops=2, n_streams=2)
    model = Transformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    _, loss = model(x, targets=x)
    loss.backward()
    assert model.loop_gate.grad is not None and model.loop_gate.grad.abs().sum() > 0
    assert model.blocks[1].mix_attn.res.grad.abs().sum() > 0

    for name in ("adamw", "muon"):
        opts = build_optimizers(model, name=name, lr=1e-3)
        gate_group = opts[-1].param_groups[-1]
        assert gate_group["lr"] == 1e-3 * GATE_LR_MULT
        gate_ids = {id(p) for p in gate_group["params"]}
        assert id(model.loop_gate) in gate_ids and id(model.blocks[0].mix_mlp.res) in gate_ids
        # Muon orthogonalizes weight matrices. A 2x2 table of mixing logits is not one.
        assert all(id(p) not in gate_ids for opt in opts[:-1] for g in opt.param_groups for p in g["params"])

    out = model.generate(x[:, :4], max_new_tokens=6, temperature=0.0)
    assert out.shape == (2, 10)
