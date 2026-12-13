"""Tests for instruction fine-tuning data (Lesson 11) and chat models you can try (Lessons 11 to 15)."""

from __future__ import annotations

import json

import tiktoken
import torch

from lab.model import Transformer, load_model
from lab.post_train import (
    TOOL_ERROR,
    ByteChatTokenizer,
    build_sft_dataset,
    chat_turns,
    post_train_model_config,
    save_chat_model,
    toy_tool,
)
from scripts.train_instruct import HELD_OUT_TOPICS, TRAIN_TOPICS, build_examples, instruction, mentions


def test_held_out_topics_never_appear_in_training_prompts() -> None:
    assert not set(TRAIN_TOPICS) & set(HELD_OUT_TOPICS)
    assert instruction("apple").startswith("Write a story about an apple.")
    assert instruction("dog").startswith("Write a story about a dog.")


def test_mentions_matches_whole_words_and_plurals() -> None:
    assert mentions("Two Dogs ran.", "dog") and mentions("a bunny hopped", "bunny")
    assert not mentions("The dogma was old.", "dog") and not mentions("a category", "cat")


def test_instruction_examples_mask_the_prompt_and_only_use_stories_about_the_topic() -> None:
    enc = tiktoken.get_encoding("gpt2")
    about_dog = "The dog was happy. The dog ran to the park. A boy threw a ball and the dog got it."
    passing = "Lily went to the park and played all day. Later she saw a dog. Then she went home."
    examples = build_examples([about_dog, passing], ["dog"], enc, seq_len=64, limit=10)
    assert len(examples) == 1

    x, y = examples[0]
    n_prompt = len(enc.encode_ordinary(instruction("dog")))
    assert len(x) == len(y)
    assert y[: n_prompt - 1] == [-100] * (n_prompt - 1)
    # From the last prompt token on, each target is the next input token, ending in end-of-text
    assert y[n_prompt - 1 : -1] == x[n_prompt:] and y[-1] == enc.eot_token
    assert enc.decode(x[:n_prompt]) == instruction("dog")


def test_toy_tool_returns_the_shapes_the_sft_dataset_teaches() -> None:
    assert json.loads(toy_tool("Compute 41 + 7 using calc.", "CALL calc(41+7)"))["result"] == 48
    assert json.loads(toy_tool("", "CALL calc(6*7)"))["result"] == 42
    assert json.loads(toy_tool("", "CALL lookup(Tokyo)"))["currency"] == "JPY"
    assert json.loads(toy_tool("Quote total price for 4x ram-kit.", "CALL price(ram-kit)"))["total_usd"] == 100
    for user, call in [("", "CALL lookup(Atlantis)"), ("", "CALL rm(-rf)"), ("no quantity", "CALL price(ram-kit)")]:
        assert toy_tool(user, call) == TOOL_ERROR

    # Same keys as the training data, so a trained model reads the field it learned to read
    train, _ = build_sft_dataset(n_train=3, n_val=0)
    for ex in train:
        made = json.loads(toy_tool(ex["turns"][1]["content"], ex["tool_call"]))
        assert made.keys() == json.loads(ex["turns"][3]["content"]).keys()


def test_saved_chat_model_round_trips_and_replies(tmp_path) -> None:
    torch.manual_seed(0)
    model = Transformer(post_train_model_config(seq_len=128))
    path = save_chat_model(model, tmp_path, "Be terse.", ["one", "two", "one", "three", "four", "five"], tools=True)
    meta = json.loads((tmp_path / "chat.json").read_text())
    assert meta == {"system": "Be terse.", "tools": True, "examples": ["one", "two", "three", "four"]}

    loaded = load_model(path)
    tok = ByteChatTokenizer()
    turns = chat_turns(loaded, tok, meta["system"], "Compute 1 + 1 using calc.", torch.device("cpu"), tools=True)
    assert turns[0]["role"] == "assistant" and all(isinstance(t["content"], str) for t in turns)
    # A tool turn appears only after a CALL, and is always followed by a final assistant turn
    if turns[0]["content"].startswith("CALL "):
        assert [t["role"] for t in turns] == ["assistant", "tool", "assistant"]
    else:
        assert len(turns) == 1
