"""Property-based regression tests for every ML, RL, and post-training bug fixed in StepZero."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from lab.model import KVCache, MLACache, ModelConfig, Transformer, load_model, save_model
from lab.post_train import (
    AST_ID,
    END_ID,
    ByteChatTokenizer,
    LoRALinear,
    apply_lora,
    build_preference_dataset,
    build_sft_dataset,
    dpo_loss,
    merge_lora,
    pad_sft_batch,
    post_train_model_config,
)
from lab.rl import VectorCartPole, compute_gae
from scripts.train_m1 import PRESETS, autocast_ctx, decode_tokens, load_cached_peak_tflops
from scripts.train_ppo import evaluate_policy


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
@pytest.mark.parametrize("bf16", [True, False])
def test_property_training_never_autocasts_to_fp16(monkeypatch, device: str, bf16: bool) -> None:
    """FP16 without a GradScaler makes Muon diverge, so training is BF16 or plain FP32."""
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: bf16)
    ctx = autocast_ctx(torch.device(device))
    if device == "cuda" and bf16:
        assert ctx.fast_dtype is torch.bfloat16
    else:
        assert not isinstance(ctx, torch.amp.autocast)


@pytest.mark.parametrize("n_experts,top_k", [(2, 1), (4, 1), (8, 1), (4, 2), (8, 2)])
def test_property_moe_router_always_gets_task_gradient(n_experts: int, top_k: int) -> None:
    """For any (n_experts, top_k) including top_k=1 with aux_loss_coef=0, router grad is non-zero."""
    torch.manual_seed(n_experts * 31 + top_k)
    cfg = ModelConfig(
        vocab_size=64,
        seq_len=32,
        n_layers=2,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        n_experts=n_experts,
        top_k=top_k,
        d_ff_expert=32,
        aux_loss_coef=0.0,
    )
    model = Transformer(cfg)
    assert model.active_params() < model.num_params()

    x = torch.randint(0, cfg.vocab_size, (2, 12))
    y = torch.randint(0, cfg.vocab_size, (2, 12))
    _, loss = model(x, targets=y)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    router_grads = [
        p.grad for name, p in model.named_parameters() if "router" in name and p.grad is not None
    ]
    assert len(router_grads) == cfg.n_layers
    for g in router_grads:
        assert torch.isfinite(g).all()
        assert g.abs().sum().item() > 0.0


def test_property_gae_never_leaks_across_episode_boundaries() -> None:
    """Perturbing rewards/values after any done=1 boundary must leave earlier advantages identical."""
    rng = torch.Generator().manual_seed(101)
    for trial in range(15):
        t_steps, n_envs = 12, 4
        rewards = torch.randn((t_steps, n_envs), generator=rng)
        values = torch.randn((t_steps, n_envs), generator=rng)
        dones = torch.zeros((t_steps, n_envs))
        cut = (trial % (t_steps - 2)) + 1
        dones[cut, :] = 1.0
        next_val = torch.randn((n_envs,), generator=rng)

        adv_a, ret_a = compute_gae(rewards, values, dones, next_val, gamma=0.99, gae_lambda=0.95)

        # Inject huge noise strictly after the episode boundary
        rewards_b = rewards.clone()
        values_b = values.clone()
        rewards_b[cut + 1 :] += 500.0
        values_b[cut + 1 :] -= 500.0
        next_val_b = next_val + 1000.0
        adv_b, ret_b = compute_gae(rewards_b, values_b, dones, next_val_b, gamma=0.99, gae_lambda=0.95)

        torch.testing.assert_close(adv_a[: cut + 1], adv_b[: cut + 1], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ret_a[: cut + 1], ret_b[: cut + 1], atol=1e-6, rtol=1e-6)


def test_property_cartpole_truncation_isolates_final_obs_from_reset() -> None:
    """Any env hitting MAX_STEPS reports truncated=1, terminated=0, and distinct pre-reset final_obs."""
    for seed in range(5):
        env = VectorCartPole(n_envs=6, device=torch.device("cpu"), seed=seed)
        # Put all envs well away from reset box [-0.05, 0.05] but still upright
        env.state = torch.tensor([[0.8, 0.0, 0.01, 0.0]] * 6)
        trunc_idx = seed % 6
        env.ep_len = torch.zeros(6, dtype=torch.long)
        env.ep_len[trunc_idx] = VectorCartPole.MAX_STEPS - 1

        obs, _, term, trunc, final_obs, finished = env.step(torch.ones(6, dtype=torch.long))
        assert term[trunc_idx].item() == 0.0
        assert trunc[trunc_idx].item() == 1.0
        assert finished == [VectorCartPole.MAX_STEPS]
        assert abs(final_obs[trunc_idx, 0].item() - 0.8) < 0.05
        assert abs(obs[trunc_idx, 0].item()) <= 0.05
        for j in range(6):
            if j != trunc_idx:
                assert trunc[j].item() == 0.0


@pytest.mark.parametrize("n_solved", [0, 2, 4, 8, 12, 16])
def test_property_evaluate_policy_exact_solved_fraction(n_solved: int) -> None:
    """For any subset of k/16 balanced envs, early failures never bias solved_rate away from k/16."""

    class PartialBalancer:
        def actor(self, obs: torch.Tensor) -> torch.Tensor:
            n = obs.size(0)
            logits = torch.zeros((n, 2), device=obs.device)
            if n_solved > 0:
                right = (obs[:n_solved, 2] + 0.1 * obs[:n_solved, 3]) > 0
                logits[:n_solved, 1] = torch.where(right, 1.0, -1.0)
            if n_solved < n:
                logits[n_solved:, 1] = 1.0
            return logits

    _, solved_rate = evaluate_policy(PartialBalancer(), torch.device("cpu"), episodes=16)  # type: ignore[arg-type]
    assert math.isclose(solved_rate, n_solved / 16.0, abs_tol=1e-6)


def test_property_sft_masking_zero_sensitivity_on_masked_positions() -> None:
    """Arbitrary logit noise on target == -100 positions must leave cross-entropy loss unchanged."""
    tok = ByteChatTokenizer()
    train, _ = build_sft_dataset(n_train=12, n_val=4, seed=19)
    rng = torch.Generator().manual_seed(19)

    for ex in train:
        inp, tgt = tok.encode_conversation(ex["turns"], mask_non_assistant=True)
        # Role header <|assistant|> must never be predicted as an assistant target
        for t_id, y_id in zip(inp, tgt):
            if y_id == AST_ID:
                raise AssertionError("<|assistant|> role header should be masked to -100")
        # At least one assistant <|end|> stop token must be unmasked
        assert END_ID in tgt

        xs, ys = pad_sft_batch([(inp, tgt)], max_len=384, device=torch.device("cpu"))
        logits = torch.randn((1, xs.size(1), tok.vocab_size), generator=rng)
        masked_pos = ys == -100
        assert bool(masked_pos.any()) and bool((~masked_pos).any())

        loss_clean = F.cross_entropy(logits.view(-1, tok.vocab_size), ys.view(-1), ignore_index=-100)
        noisy = logits.clone()
        noisy[masked_pos] += 1000.0
        loss_noisy = F.cross_entropy(noisy.view(-1, tok.vocab_size), ys.view(-1), ignore_index=-100)
        torch.testing.assert_close(loss_clean, loss_noisy, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("rank,alpha", [(1, 2.0), (4, 8.0), (8, 16.0), (16, 8.0)])
def test_property_lora_zero_init_and_exact_merge(rank: int, alpha: float) -> None:
    """For any (rank, alpha), LoRA preserves base output at init and merges identically after updates."""
    torch.manual_seed(rank * 17 + int(alpha))
    cfg = post_train_model_config(seq_len=64)
    model = Transformer(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 20))

    with torch.no_grad():
        base_logits, _ = model(x)

    trainable, base_total = apply_lora(model, rank=rank, alpha=alpha)
    assert 0 < trainable < base_total
    with torch.no_grad():
        init_logits, _ = model(x)
    torch.testing.assert_close(base_logits, init_logits, atol=1e-5, rtol=1e-5)

    for m in model.modules():
        if isinstance(m, LoRALinear):
            with torch.no_grad():
                m.lora_A.normal_(0.0, 0.05)
                m.lora_B.normal_(0.0, 0.05)

    with torch.no_grad():
        adapted_logits, _ = model(x)
    merge_lora(model)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    with torch.no_grad():
        merged_logits, _ = model(x)
    torch.testing.assert_close(adapted_logits, merged_logits, atol=1e-4, rtol=1e-4)


def test_property_dpo_disjoint_splits_and_monotonicity() -> None:
    """DPO train/val splits are strictly disjoint across seeds, and loss is monotonic in chosen logp."""
    for seed in (0, 7, 42, 99):
        train, val = build_preference_dataset(n_train=40, n_val=24, seed=seed)
        assert {p["term"] for p in train}.isdisjoint({p["term"] for p in val})
        assert {p["prompt"] for p in train}.isdisjoint({p["prompt"] for p in val})
        assert {p["chosen"] for p in train}.isdisjoint({p["chosen"] for p in val})

    rng = random.Random(123)
    for _ in range(20):
        beta = rng.uniform(0.01, 1.0)
        ref_c = torch.tensor([rng.uniform(-30, -1), rng.uniform(-30, -1)])
        ref_r = torch.tensor([rng.uniform(-30, -1), rng.uniform(-30, -1)])
        lens = torch.tensor([20, 35])

        s0 = dpo_loss(ref_c, ref_r, ref_c, ref_r, beta=beta, chosen_lens=lens, rejected_lens=lens)
        assert math.isclose(s0.loss.item(), math.log(2.0), rel_tol=1e-5)
        assert math.isclose(s0.margin.item(), 0.0, abs_tol=1e-6)
        assert math.isclose(s0.log_ratio_drift.item(), 0.0, abs_tol=1e-6)

        delta = rng.uniform(0.5, 5.0)
        s_up = dpo_loss(
            ref_c + delta, ref_r - delta, ref_c, ref_r, beta=beta, chosen_lens=lens, rejected_lens=lens
        )
        assert s_up.loss.item() < s0.loss.item()
        assert s_up.margin.item() > 0.0
        assert s_up.log_ratio_drift.item() > 0.0


@pytest.mark.parametrize("attn_type", ["gqa", "mla"])
def test_property_cache_equivalence_across_random_splits(attn_type: str) -> None:
    """Cached prefill+decode matches full uncached forward across arbitrary prefill split points."""
    torch.manual_seed(55 if attn_type == "gqa" else 77)
    cfg = ModelConfig(
        vocab_size=64,
        seq_len=32,
        n_layers=2,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        attn_type=attn_type,
        kv_lora_rank=16,
        rope_head_dim=4,
    )
    model = Transformer(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 18))

    with torch.no_grad():
        full_logits, _ = model(tokens)
        for split in (1, 5, 11, 17):
            cache: KVCache | MLACache
            if attn_type == "mla":
                cache = MLACache(cfg.n_layers, 2, cfg.seq_len, cfg.kv_lora_rank, cfg.rope_head_dim, tokens.device, torch.float32)
            else:
                cache = KVCache(cfg.n_layers, 2, cfg.n_kv_heads, cfg.seq_len, cfg.head_dim, tokens.device, torch.float32)
            prefill, _ = model(tokens[:, :split], kv_cache=cache)
            torch.testing.assert_close(prefill, full_logits[:, :split], atol=1e-4, rtol=1e-4)
            for pos in range(split, tokens.size(1)):
                step, _ = model(tokens[:, pos : pos + 1], kv_cache=cache)
                torch.testing.assert_close(step, full_logits[:, pos : pos + 1], atol=1e-4, rtol=1e-4)


def test_property_preset_param_counts_and_mfu_cache_safety(tmp_path: Path) -> None:
    """Preset parameter counts match documented targets and unmeasured devices never get stale TFLOPS."""
    expected_m = {"tiny": 28.8, "small": 114.1, "medium": 277.0}
    for name, target_m in expected_m.items():
        p = PRESETS[name]
        cfg = ModelConfig(
            seq_len=p["seq_len"],
            n_layers=p["n_layers"],
            d_model=p["d_model"],
            n_heads=p["n_heads"],
            n_kv_heads=p["n_kv_heads"],
            d_ff=p["d_ff"],
        )
        # Compute analytical param count without allocating 277M weights in RAM
        emb = cfg.vocab_size * cfg.d_model
        attn = cfg.n_layers * (
            cfg.d_model * cfg.d_model
            + 2 * cfg.d_model * (cfg.n_kv_heads * cfg.head_dim)
            + cfg.d_model * cfg.d_model
            + (2 * cfg.head_dim if cfg.qk_norm else 0)
        )
        mlp = cfg.n_layers * (3 * cfg.d_model * cfg.d_ff)
        norms = (2 * cfg.n_layers + 1) * cfg.d_model
        total_m = (emb + attn + mlp + norms) / 1e6
        assert abs(total_m - target_m) / target_m < 0.01, f"{name}: got {total_m:.2f}M vs {target_m}M"

    # Unmeasured cache must return None; mismatched GPU name must also return None
    assert load_cached_peak_tflops(tmp_path, "Some Laptop GPU") is None
    (tmp_path / ".gpu_peak_tflops.json").write_text('{"device": "RTX 5090", "tflops": 231.6}\n')
    assert load_cached_peak_tflops(tmp_path, "Some Laptop GPU") is None
    assert load_cached_peak_tflops(tmp_path, "RTX 5090") == 231.6


@pytest.mark.parametrize("attn_type,n_experts", [("gqa", 1), ("mla", 1), ("gqa", 4)])
def test_property_saved_model_reloads_to_same_predictions(
    tmp_path: Path, attn_type: str, n_experts: int
) -> None:
    """save_model -> load_model keeps logits (within fp16 rounding) and re-ties lm_head."""
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=128, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, seq_len=32,
        attn_type=attn_type, rope_head_dim=8, kv_lora_rank=16, n_experts=n_experts, top_k=2,
    )
    model = Transformer(cfg).eval()
    path = tmp_path / "model.pt"
    save_model(model, path)
    loaded = load_model(path)

    assert loaded.cfg == cfg
    assert loaded.lm_head.weight is loaded.tok_emb.weight
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        a, _ = model(x)
        b, _ = loaded(x)
    torch.testing.assert_close(a, b, atol=2e-2, rtol=0)
    assert (a.argmax(-1) == b.argmax(-1)).float().mean() > 0.95


@pytest.mark.parametrize("attn_type", ["gqa", "mla"])
def test_property_attention_is_shift_invariant_with_trained_qk_norm_gains(attn_type: str) -> None:
    """RoPE attention must depend only on relative position, even after QK-Norm gains drift."""
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64, n_layers=1, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, seq_len=64,
        attn_type=attn_type, rope_head_dim=8, kv_lora_rank=16,
    )
    model = Transformer(cfg).eval()
    attn = model.blocks[0].attn
    with torch.no_grad():
        for name, p in attn.named_parameters():
            if "norm" in name:
                p.copy_(torch.rand_like(p) + 0.5)
        x = torch.randn(1, 8, cfg.d_model)
        outs = [
            attn(x, model.rope_cos[off : off + 8], model.rope_sin[off : off + 8], None)
            for off in (0, 5, 40)
        ]
    for other in outs[1:]:
        torch.testing.assert_close(outs[0], other, atol=1e-5, rtol=0)


@pytest.mark.parametrize("seed", range(6))
def test_property_cached_decoding_matches_full_forward_for_any_architecture_mix(seed: int) -> None:
    """Local windows, loops, and streams in any combination must not change what the cache computes."""
    rng = random.Random(seed)
    cfg = ModelConfig(
        vocab_size=97,
        seq_len=48,
        n_layers=rng.choice([2, 4, 5, 8]),
        d_model=32,
        n_heads=4,
        n_kv_heads=rng.choice([1, 2, 4]),
        d_ff=64,
        local_window=rng.choice([0, 3, 7]),
        global_every=rng.choice([1, 2, 3]),
        n_loops=rng.choice([1, 2, 3]),
        n_streams=rng.choice([1, 2, 4]),
    )
    torch.manual_seed(seed)
    model = Transformer(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "mix_" in name or name == "loop_gate":
                p.add_(torch.randn_like(p))
        tokens = torch.randint(0, cfg.vocab_size, (2, 20))
        full, _ = model(tokens)
        cache = KVCache(len(cfg.layer_schedule), 2, cfg.n_kv_heads, cfg.seq_len, cfg.head_dim, tokens.device, torch.float32)
        split = rng.randint(1, 12)
        got = [model(tokens[:, :split], kv_cache=cache)[0]]
        got += [model(tokens[:, i : i + 1], kv_cache=cache)[0] for i in range(split, 20)]
    torch.testing.assert_close(torch.cat(got, dim=1), full, atol=1e-4, rtol=1e-4)
    assert len(cfg.layer_schedule) == cfg.n_layers + (cfg.n_loops - 1) * (cfg.loop_span[1] - cfg.loop_span[0])


@pytest.mark.parametrize("seed", range(5))
def test_property_cleaning_a_corpus_twice_changes_nothing_and_never_invents_text(seed: int) -> None:
    from lab.data import clean_corpus, make_dirty_corpus, quality_problem

    rng = random.Random(seed)
    words = "the a dog cat ran saw big red ball tree park mom dad said happy day little girl boy played".split()
    clean = [" ".join(rng.choice(words) for _ in range(rng.randint(60, 120))) + "." for _ in range(300)]
    dirty, _ = make_dirty_corpus(clean, seed=seed, n_viral=10)
    kept, removed = clean_corpus(dirty)
    assert set(kept) <= set(dirty) and len(kept) + sum(removed.values()) == len(dirty)
    assert all(quality_problem(doc) is None for doc in kept)
    again, removed_again = clean_corpus(kept)
    assert again == kept and sum(removed_again.values()) == 0


def test_property_sampled_padding_ids_never_crash_decoding() -> None:
    """The model's vocabulary is padded past GPT-2's 50,257 tokens. A barely trained model
    can sample a padding id, and decoding one used to crash the trainer at its first eval."""
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    vocab = ModelConfig().vocab_size
    assert vocab > enc.n_vocab
    rng = random.Random(0)
    for _ in range(50):
        ids = [rng.randrange(vocab) for _ in range(64)] + [rng.randrange(enc.n_vocab, vocab)]
        with pytest.raises(KeyError):
            enc.decode(ids)
        assert decode_tokens(enc, ids) == enc.decode([t for t in ids if t < enc.n_vocab])
    assert decode_tokens(enc, list(range(enc.n_vocab, vocab))) == ""
    text = "Once upon a time"
    assert decode_tokens(enc, enc.encode_ordinary(text)) == text
