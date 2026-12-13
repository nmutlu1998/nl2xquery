"""LoRA supervised fine-tuning (transformers + PEFT).

Loss is computed on the assistant turn only. ``init_adapter`` continues training
from an existing adapter, which implements the SQL->target sequential FT
baseline (stage 1: NL->SQL on Spider, stage 2: k target examples).

    python -m nl2xq.training.lora --config configs/train/direct_mql_k50.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from nl2xq.data.examples import read_jsonl


@dataclass
class LoRAConfig:
    base_model: str
    train_file: str
    output_dir: str
    eval_file: str | None = None
    init_adapter: str | None = None
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: Any = "all-linear"
    lr: float = 2e-4
    epochs: float = 3.0
    min_steps: int = 100            # small-k runs get at least this many optimizer steps
    batch_size: int = 4
    grad_accum: int = 4
    max_len: int = 2048
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    seed: int = 0
    bf16: bool = True
    gradient_checkpointing: bool = True
    load_in_4bit: bool = False       # QLoRA: 4-bit base (bitsandbytes), for GPUs under ~40 GB
    limit: int | None = None         # use only the first N records (after shuffling by seed)
    extra: dict[str, Any] = field(default_factory=dict)


def tokenize_record(tok, rec: dict[str, Any], max_len: int) -> dict[str, list[int]] | None:
    msgs = rec["messages"]
    assert msgs[-1]["role"] == "assistant"
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs, tokenize=False)
    if not full.startswith(prompt):      # some templates re-render the prompt; fall back to concat
        full = prompt + msgs[-1]["content"] + (tok.eos_token or "")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(f_ids) > max_len:
        if len(p_ids) >= max_len - 16:
            return None                  # prompt alone too long: drop
        f_ids = f_ids[:max_len]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels[:len(f_ids)]}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, feats: list[dict[str, list[int]]]):
        import torch
        n = max(len(f["input_ids"]) for f in feats)
        def pad(key, val):
            return torch.tensor([f[key] + [val] * (n - len(f[key])) for f in feats])
        return {"input_ids": pad("input_ids", self.pad_id), "attention_mask": pad("attention_mask", 0),
                "labels": pad("labels", -100)}


def quant_kw(load_in_4bit: bool, compute_dtype) -> dict[str, Any]:
    """``quantization_config=`` for a 4-bit NF4 base (QLoRA), or nothing."""
    if not load_in_4bit:
        return {}
    from transformers import BitsAndBytesConfig
    return {"quantization_config": BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype)}


def dtype_kw(dtype) -> dict[str, Any]:
    """``dtype=`` (transformers >= 4.56) or ``torch_dtype=`` (older)."""
    import transformers
    try:
        major, minor = (int(x) for x in str(transformers.__version__).split(".")[:2])
    except (AttributeError, ValueError):
        return {"dtype": dtype}
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


# The steps below are what :func:`train` runs; the training notebooks call them
# one cell at a time.
def load_tokenizer(cfg: LoRAConfig):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_features(cfg: LoRAConfig, tok) -> tuple[list[dict], list[dict] | None, dict[str, Any]]:
    """Tokenised train (and eval) features plus length statistics."""
    recs = list(read_jsonl(cfg.train_file))
    random.Random(cfg.seed).shuffle(recs)
    if cfg.limit:
        recs = recs[: cfg.limit]
    feats = [f for f in (tokenize_record(tok, r, cfg.max_len) for r in recs) if f is not None]
    eval_feats = None
    if cfg.eval_file:
        eval_feats = [f for f in (tokenize_record(tok, r, cfg.max_len) for r in read_jsonl(cfg.eval_file)) if f]
    if recs and not feats:
        raise ValueError(f"all {len(recs)} records have prompts longer than max_len={cfg.max_len}: raise max_len")
    lens = sorted(len(f["input_ids"]) for f in feats) or [0]
    stats = {"records": len(recs), "kept": len(feats), "dropped_too_long": len(recs) - len(feats),
             "truncated": sum(1 for x in lens if x >= cfg.max_len),
             "len_median": lens[len(lens) // 2], "len_max": lens[-1],
             "target_tokens": sum(sum(1 for t in f["labels"] if t != -100) for f in feats)}
    return feats, eval_feats, stats


def load_model(cfg: LoRAConfig):
    """Base model with a fresh LoRA, or continuing ``init_adapter`` (sequential FT)."""
    import torch
    from peft import LoraConfig as PeftLoraConfig
    from peft import PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, set_seed
    set_seed(cfg.seed)
    dt = torch.bfloat16 if cfg.bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, device_map="auto", **dtype_kw(dt), **quant_kw(cfg.load_in_4bit, dt))
    if cfg.load_in_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.gradient_checkpointing)
    elif cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    if cfg.init_adapter:
        model = PeftModel.from_pretrained(model, cfg.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, PeftLoraConfig(
            r=cfg.r, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout, target_modules=cfg.target_modules,
            task_type="CAUSAL_LM"))
    return model


def effective_epochs(cfg: LoRAConfig, n_feats: int) -> float:
    """``epochs``, raised so that small-k runs still get ``min_steps`` optimizer steps."""
    steps_per_epoch = max(1, math.ceil(n_feats / (cfg.batch_size * cfg.grad_accum)))
    return max(cfg.epochs, cfg.min_steps / steps_per_epoch)


def make_trainer(cfg: LoRAConfig, model, tok, feats, eval_feats=None):
    from transformers import Trainer, TrainingArguments
    epochs = effective_epochs(cfg, len(feats))
    total_steps = math.ceil(max(1, math.ceil(len(feats) / (cfg.batch_size * cfg.grad_accum))) * epochs)
    args = TrainingArguments(   # warmup as steps: `warmup_ratio` was removed in transformers 5
        output_dir=cfg.output_dir, per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum, learning_rate=cfg.lr,
        num_train_epochs=epochs, warmup_steps=int(cfg.warmup_ratio * total_steps),
        weight_decay=cfg.weight_decay, lr_scheduler_type="cosine",
        logging_steps=10, save_strategy="no", eval_strategy="epoch" if eval_feats else "no",
        bf16=cfg.bf16, seed=cfg.seed, report_to=[], remove_unused_columns=False)
    return Trainer(model=model, args=args, train_dataset=feats, eval_dataset=eval_feats,
                   data_collator=Collator(tok.pad_token_id))


def save_adapter(cfg: LoRAConfig, model, tok, n_train: int) -> str:
    out = Path(cfg.output_dir)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "nl2xq_train_config.json").write_text(json.dumps(
        {**asdict(cfg), "n_train": n_train, "effective_epochs": effective_epochs(cfg, n_train)}, indent=2))
    return str(out)


def train(cfg: LoRAConfig) -> str:
    tok = load_tokenizer(cfg)
    feats, eval_feats, _ = load_features(cfg, tok)
    model = load_model(cfg)
    make_trainer(cfg, model, tok, feats, eval_feats).train()
    return save_adapter(cfg, model, tok, len(feats))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides key=value (JSON values)")
    a = ap.parse_args()
    d = json.loads(Path(a.config).read_text())
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            d[k] = json.loads(v)
        except json.JSONDecodeError:
            d[k] = v
    print(train(LoRAConfig(**d)))


if __name__ == "__main__":
    main()
