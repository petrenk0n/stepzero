"""Milestone 4 (Part 1): SFT chat formatting with -100 loss masking, LoRA, and DPO."""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from lab.model import ModelConfig, Transformer, save_model


# Compact byte-level chat tokenizer (256 UTF-8 bytes + 8 special role/control tokens).
# Keeps SFT & DPO runs self-contained (zero downloads) while exercising the exact
# Transformer from lab/model.py.
PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
SYS_ID = 259
USR_ID = 260
AST_ID = 261
TOOL_ID = 262
END_ID = 263
CHAT_VOCAB_SIZE = 264

ROLE_TO_ID: dict[str, int] = {
    "system": SYS_ID,
    "user": USR_ID,
    "assistant": AST_ID,
    "tool": TOOL_ID,
}


class ByteChatTokenizer:
    """Zero-dependency UTF-8 byte tokenizer with dedicated chat & tool role tokens."""

    vocab_size: int = CHAT_VOCAB_SIZE
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    end_id: int = END_ID

    def encode_text(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode_ids(self, ids: list[int]) -> str:
        raw = bytes(i for i in ids if 0 <= i < 256)
        return raw.decode("utf-8", errors="replace")

    def encode_conversation(
        self,
        turns: list[dict[str, str]],
        *,
        mask_non_assistant: bool = True,
    ) -> tuple[list[int], list[int]]:
        """Encode multi-turn chat into shifted (input_ids, target_ids).

        When mask_non_assistant=True, every system, user, and tool-output token has
        target = -100 so F.cross_entropy(..., ignore_index=-100) computes loss and
        gradients exclusively on assistant-generated tokens (plus each turn's <|end|>).
        """
        seq: list[int] = [BOS_ID]
        is_assistant: list[bool] = [False]

        for turn in turns:
            role = turn["role"]
            role_id = ROLE_TO_ID[role]
            body = self.encode_text(turn["content"])
            seq.append(role_id)
            is_assistant.append(False)
            seq.extend(body)
            is_assistant.extend([role == "assistant"] * len(body))
            seq.append(END_ID)
            is_assistant.append(role == "assistant")

        seq.append(EOS_ID)
        is_assistant.append(False)

        input_ids = seq[:-1]
        raw_targets = seq[1:]
        target_mask = is_assistant[1:]

        if mask_non_assistant:
            targets = [tok if keep else -100 for tok, keep in zip(raw_targets, target_mask)]
        else:
            targets = list(raw_targets)
        return input_ids, targets

    def encode_prompt_for_generation(self, turns: list[dict[str, str]]) -> list[int]:
        """Encode prefix turns and open the next assistant turn with <|assistant|>."""
        seq: list[int] = [BOS_ID]
        for turn in turns:
            seq.append(ROLE_TO_ID[turn["role"]])
            seq.extend(self.encode_text(turn["content"]))
            seq.append(END_ID)
        seq.append(AST_ID)
        return seq


def pad_sft_batch(
    examples: list[tuple[list[int], list[int]]],
    max_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad (input_ids, targets) pairs; padding targets are always -100."""
    seq_len = min(max_len, max(len(x) for x, _ in examples))
    xs = torch.full((len(examples), seq_len), PAD_ID, dtype=torch.long, device=device)
    ys = torch.full((len(examples), seq_len), -100, dtype=torch.long, device=device)
    for i, (inp, tgt) in enumerate(examples):
        n = min(len(inp), seq_len)
        xs[i, :n] = torch.tensor(inp[:n], dtype=torch.long, device=device)
        ys[i, :n] = torch.tensor(tgt[:n], dtype=torch.long, device=device)
    return xs, ys


SFT_CITIES = [
    ("Tokyo", "JPY", 9),
    ("London", "GBP", 0),
    ("Berlin", "EUR", 1),
    ("Toronto", "CAD", -5),
    ("Austin", "USD", -6),
    ("Seoul", "KRW", 9),
    ("Zurich", "CHF", 1),
    ("Sydney", "AUD", 10),
]
TOOL_ERROR = '{"status":"error","msg":"unknown tool call"}'


def toy_tool(user_msg: str, call: str) -> str:
    """Answer one of the three tool calls build_sft_dataset teaches, for trying a saved model.

    Training reads tool output from the dataset. This computes the same JSON shapes for a
    request someone types, with fixed values where the dataset used random ones.
    """
    if m := re.fullmatch(r"CALL calc\((\d+)([+*])(\d+)\)", call):
        a, op, b = int(m[1]), m[2], int(m[3])
        result = a + b if op == "+" else a * b
        return f'{{"id":"req_1000","status":"ok","latency_ms":12,"expr":"{a}{op}{b}","result":{result}}}'
    if m := re.fullmatch(r"CALL lookup\((\w+)\)", call):
        for city, currency, utc in SFT_CITIES:
            if city == m[1]:
                return (
                    f'{{"id":"geo_1000","city":"{city}","currency":"{currency}",'
                    f'"utc_offset":{utc},"temp_c":21,"source":"sensor-v2"}}'
                )
    if m := re.fullmatch(r"CALL price\(([\w-]+)\)", call):
        qty = re.search(r"(\d+)x", user_msg)
        if qty:
            n = int(qty[1])
            return (
                f'{{"sku":"SKU-100","item":"{m[1]}","qty":{n},'
                f'"unit_usd":25,"total_usd":{n * 25},"stock":"in"}}'
            )
    return TOOL_ERROR


def save_chat_model(
    model: Transformer, run_dir, system: str, examples: list[str], tools: bool = False
) -> Path:
    """Save a byte-level chat model plus what scripts/generate.py needs to talk to it."""
    path = Path(run_dir) / "model.pt"
    save_model(model, path)
    meta = {"system": system, "tools": tools, "examples": list(dict.fromkeys(examples))[:4]}
    (Path(run_dir) / "chat.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


def chat_turns(
    model: Transformer,
    tok: "ByteChatTokenizer",
    system: str,
    user_msg: str,
    device: torch.device,
    tools: bool = False,
) -> list[dict[str, str]]:
    """Greedy reply to one user message. With tools, a CALL is run and the model answers again."""
    turns = [{"role": "system", "content": system}] if system else []
    turns.append({"role": "user", "content": user_msg})
    reply = [{"role": "assistant", "content": generate_reply(model, tok, turns, device)}]
    if tools and reply[0]["content"].startswith("CALL "):
        reply.append({"role": "tool", "content": toy_tool(user_msg, reply[0]["content"])})
        final = generate_reply(model, tok, turns + reply, device)
        reply.append({"role": "assistant", "content": final})
    return reply


def build_sft_dataset(n_train: int = 480, n_val: int = 96, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Generate multi-turn tool-use & instruction conversations.

    Each conversation includes a verbose system prompt, user query, an assistant
    tool call, a noisy JSON tool output (masked to -100 in proper SFT), and a
    concise final assistant answer. Roughly 65-75% of tokens are non-assistant,
    making the masked vs unmasked SFT ablation clear and measurable.
    """
    rng = random.Random(seed)
    cities = SFT_CITIES
    items =["gpu-node", "nvme-disk", "ram-kit", "fan-pack", "psu-unit", "nic-card"]
    system_msg = (
        "You are a terse lab assistant. Call tools when needed and answer in one line."
    )

    def make_example(idx: int) -> dict:
        kind = idx % 3
        if kind == 0:
            # Multi-turn calculator tool call with noisy tool metadata
            a = rng.randint(12, 89)
            b = rng.randint(3, 19)
            op = rng.choice(["+", "*"])
            ans = a + b if op == "+" else a * b
            req_id = f"req_{rng.randint(1000, 9999)}"
            lat_ms = rng.randint(4, 38)
            user_msg = f"Compute {a} {op} {b} using calc."
            tool_call = f"CALL calc({a}{op}{b})"
            tool_out = (
                f'{{"id":"{req_id}","status":"ok","latency_ms":{lat_ms},'
                f'"expr":"{a}{op}{b}","result":{ans}}}'
            )
            final_msg = f"Answer: {ans}"
            turns = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": tool_call},
                {"role": "tool", "content": tool_out},
                {"role": "assistant", "content": final_msg},
            ]
            return {
                "turns": turns,
                "eval_prefix": turns[:-1],
                "expected": final_msg,
                "tool_call": tool_call,
            }

        if kind == 1:
            # Multi-turn lookup tool call (tests reading key field from JSON tool output)
            city, curr, utc = rng.choice(cities)
            temp_c = rng.randint(-4, 34)
            req_id = f"geo_{rng.randint(1000, 9999)}"
            user_msg = f"Check currency and temperature for {city}."
            tool_call = f"CALL lookup({city})"
            tool_out = (
                f'{{"id":"{req_id}","city":"{city}","currency":"{curr}",'
                f'"utc_offset":{utc},"temp_c":{temp_c},"source":"sensor-v2"}}'
            )
            final_msg = f"{city}: {curr}, {temp_c}C"
            turns = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": tool_call},
                {"role": "tool", "content": tool_out},
                {"role": "assistant", "content": final_msg},
            ]
            return {
                "turns": turns,
                "eval_prefix": turns[:-1],
                "expected": final_msg,
                "tool_call": tool_call,
            }

        # Multi-turn inventory total lookup
        item = rng.choice(items)
        qty = rng.randint(2, 9)
        unit_usd = rng.randint(10, 90)
        total = qty * unit_usd
        sku = f"SKU-{rng.randint(100, 999)}"
        user_msg = f"Quote total price for {qty}x {item}."
        tool_call = f"CALL price({item})"
        tool_out = (
            f'{{"sku":"{sku}","item":"{item}","qty":{qty},'
            f'"unit_usd":{unit_usd},"total_usd":{total},"stock":"in"}}'
        )
        final_msg = f"Total: ${total}"
        turns = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": tool_call},
            {"role": "tool", "content": tool_out},
            {"role": "assistant", "content": final_msg},
        ]
        return {
            "turns": turns,
            "eval_prefix": turns[:-1],
            "expected": final_msg,
            "tool_call": tool_call,
        }

    train = [make_example(i) for i in range(n_train)]
    val = [make_example(n_train + i) for i in range(n_val)]
    return train, val


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around a frozen nn.Linear: y = x W^T + (alpha / r) x A^T B^T.

    A is Kaiming-initialized and B is zero-initialized, so at step 0 delta_W = B @ A = 0
    and the wrapped layer produces the exact same output as the base model.
    """

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float | None = None) -> None:
        super().__init__()
        assert rank > 0, "LoRA rank must be positive"
        self.base = base
        self.rank = rank
        self.alpha = float(alpha if alpha is not None else 2 * rank)
        self.scale = self.alpha / rank

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        dtype = base.weight.dtype
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((rank, base.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return base_out + self.scale * lora_out

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """Fold (alpha / r) * (B @ A) permanently into a standard nn.Linear (zero inference overhead)."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta = (self.lora_B @ self.lora_A) * self.scale
        merged.weight.copy_(self.base.weight + delta)
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


DEFAULT_LORA_TARGETS = ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down")


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float | None = None,
    target_names: tuple[str, ...] = DEFAULT_LORA_TARGETS,
) -> tuple[int, int]:
    """Freeze all base weights and wrap matching nn.Linear modules with LoRALinear.

    Returns (trainable_params, total_base_params).
    """
    total_base = sum(p.numel() for p in model.parameters())
    for p in model.parameters():
        p.requires_grad_(False)

    targets = set(target_names)
    for module in model.modules():
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha))

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total_base


def merge_lora(model: nn.Module) -> nn.Module:
    """Replace every LoRALinear in-place with its merged nn.Linear for zero-overhead inference."""
    for module in model.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merged_linear())
    return model


def sequence_logprobs(
    model: Transformer,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sequence summed log-probabilities over non-masked (target != -100) tokens.

    Returns (sum_logp, token_counts) each of shape (B,).
    """
    logits, _ = model(input_ids)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    mask = targets != -100
    safe_targets = targets.masked_fill(~mask, 0)
    per_token = log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    sum_logp = (per_token * mask).sum(dim=-1)
    counts = mask.sum(dim=-1).clamp_min(1)
    return sum_logp, counts


@dataclass
class DPOStats:
    loss: torch.Tensor
    chosen_reward: torch.Tensor
    rejected_reward: torch.Tensor
    margin: torch.Tensor
    accuracy: torch.Tensor
    log_ratio_drift: torch.Tensor


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    chosen_lens: torch.Tensor | None = None,
    rejected_lens: torch.Tensor | None = None,
) -> DPOStats:
    """Direct Preference Optimization loss (Rafailov et al., 2023).

    L_DPO = -E[ log sigmoid( beta * ((log pi(y_w|x) - log pi_ref(y_w|x))
                                   - (log pi(y_l|x) - log pi_ref(y_l|x))) ) ]
    """
    chosen_logratios = policy_chosen_logps - ref_chosen_logps
    rejected_logratios = policy_rejected_logps - ref_rejected_logps
    logits = beta * (chosen_logratios - rejected_logratios)
    loss = -F.logsigmoid(logits).mean()

    chosen_r = (beta * chosen_logratios).detach()
    rejected_r = (beta * rejected_logratios).detach()
    margin = (chosen_r - rejected_r).mean()
    accuracy = (chosen_r > rejected_r).float().mean()
    # Per-token mean absolute log-ratio shift from pi_ref (drift proxy, not exact D_KL)
    c_drift = chosen_logratios.detach().abs()
    r_drift = rejected_logratios.detach().abs()
    if chosen_lens is not None:
        c_drift = c_drift / chosen_lens.float().clamp_min(1.0)
    if rejected_lens is not None:
        r_drift = r_drift / rejected_lens.float().clamp_min(1.0)
    log_ratio_drift = 0.5 * (c_drift.mean() + r_drift.mean())
    return DPOStats(
        loss=loss,
        chosen_reward=chosen_r.mean(),
        rejected_reward=rejected_r.mean(),
        margin=margin,
        accuracy=accuracy,
        log_ratio_drift=log_ratio_drift,
    )


def build_preference_dataset(
    n_train: int = 320,
    n_val: int = 80,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Build (prompt, chosen, rejected) pairs with strictly disjoint train/val topics.

    Train and validation sets use non-overlapping topics and distinct prompt phrasings so
    validation accuracy measures generalization of the preference style (concise and direct
    over sycophantic filler) rather than memorization.
    """
    rng = random.Random(seed)
    train_topics = [
        ("RMSNorm", "divides by the root-mean-square without subtracting the mean"),
        ("QK-Norm", "normalizes Q and K before attention to stop dot-product spikes"),
        ("RoPE", "rotates Q and K pairs so dot products depend on relative distance"),
        ("GQA", "shares fewer KV heads across Q heads to shrink the KV cache"),
        ("SwiGLU", "uses a SiLU gate times an up-projection before projecting back down"),
        ("KV cache", "reuses past K and V tensors during decode instead of recomputing them"),
        ("LoRA", "trains low-rank B @ A adapters while freezing the base weight matrix"),
        ("DPO", "optimizes preference pairs directly against a frozen reference policy"),
        ("Muon", "orthogonalizes 2D weight updates with Newton-Schulz iterations"),
        ("MLA", "compresses K and V into a narrow latent vector c_kv before caching"),
    ]
    val_topics = [
        ("MoE", "routes each token to only top-k experts to grow capacity at fixed FLOPs"),
        ("PPO clipping", "clamps probability ratios to [1-eps, 1+eps] to prevent collapse"),
        ("Weight tying", "shares one matrix between input embeddings and the output lm_head"),
        ("Grad clipping", "scales down gradients whenever their global L2 norm exceeds a cap"),
        ("Top-p sampling", "samples only from the smallest token set covering probability p"),
        ("WSD schedule", "warms up linearly, holds flat, and decays sharply at the end"),
    ]
    train_prefixes = [
        "Explain {term} in one sentence.",
        "What does {term} do?",
        "Why do modern LLMs use {term}?",
    ]
    val_prefixes = [
        "Give a concise summary of {term}.",
        "Define {term} briefly.",
        "How does {term} work in one line?",
    ]
    train_bad = [
        "Great question! You are completely right to ask about {term}. Honestly it is super amazing and really important in many ways!",
        "Sure thing! {term} is basically a very helpful technique that makes everything way better and faster in almost every situation.",
        "Absolutely! I totally agree that {term} is fascinating, though it really depends on your perspective and many complex factors.",
    ]
    val_bad = [
        "What an insightful question! Everyone loves {term} because it is truly wonderful and helps in so many exciting ways!",
        "Of course! I completely agree with you—{term} is super awesome and generally makes models much nicer overall.",
    ]

    def make_split(
        n: int,
        topics: list[tuple[str, str]],
        prefixes: list[str],
        bad_templates: list[str],
    ) -> list[dict]:
        out: list[dict] = []
        for idx in range(n):
            term, fact = topics[idx % len(topics)]
            prompt = rng.choice(prefixes).format(term=term)
            chosen = f"{term} {fact}."
            rejected = rng.choice(bad_templates).format(term=term)
            out.append({"term": term, "prompt": prompt, "chosen": chosen, "rejected": rejected})
        return out

    return (
        make_split(n_train, train_topics, train_prefixes, train_bad),
        make_split(n_val, val_topics, val_prefixes, val_bad),
    )


def post_train_model_config(seq_len: int = 384) -> ModelConfig:
    """Compact ~1.3M modern Transformer using lab/model.py for fast local SFT/DPO labs."""
    return ModelConfig(
        vocab_size=CHAT_VOCAB_SIZE,
        seq_len=seq_len,
        n_layers=4,
        d_model=160,
        n_heads=4,
        n_kv_heads=2,
        d_ff=448,
        qk_norm=True,
        tie_embeddings=True,
    )


@torch.inference_mode()
def generate_reply(
    model: Transformer,
    tok: ByteChatTokenizer,
    prefix_turns: list[dict[str, str]],
    device: torch.device,
    max_new_tokens: int = 48,
) -> str:
    """Greedy-decode one assistant turn until <|end|> or <|eos|>."""
    was_training = model.training
    prompt_ids = tok.encode_prompt_for_generation(prefix_turns)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=0.0)
    gen_ids = out[0, len(prompt_ids) :].tolist()
    if END_ID in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(END_ID)]
    if EOS_ID in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(EOS_ID)]
    if was_training:
        model.train()
    return tok.decode_ids(gen_ids).strip()
