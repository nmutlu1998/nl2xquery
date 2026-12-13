"""LLM backends behind one interface.

* :class:`HFClient`        -- transformers (+ optional PEFT/LoRA adapter)
* :class:`OpenAICompatClient` -- any OpenAI-compatible endpoint (DeepSeek for CoT
  traces), with an on-disk cache so traces are generated once
* :class:`MockClient`      -- deterministic function, for tests / dry runs

All clients count generated tokens so that methods can be compared at an equal
compute budget (self-consistency baseline).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

Message = dict[str, str]          # {"role": "system"|"user"|"assistant", "content": str}


@dataclass
class Generation:
    text: str
    n_tokens: int = 0


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    generated_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.generated_tokens += other.generated_tokens


class LLMClient(ABC):
    def __init__(self) -> None:
        self.usage = Usage()
        self._lock = threading.Lock()

    @abstractmethod
    def _generate(self, prompts: list[list[Message]], n: int, temperature: float,
                  max_new_tokens: int, seed: int | None) -> list[list[Generation]]:
        ...

    def generate(self, prompts: list[list[Message]], n: int = 1, temperature: float = 0.0,
                 max_new_tokens: int = 512, seed: int | None = None) -> list[list[Generation]]:
        if n > 1 and temperature == 0.0:
            raise ValueError("n > 1 requires temperature > 0")
        out = self._generate(prompts, n, temperature, max_new_tokens, seed)
        with self._lock:
            self.usage.calls += len(prompts) * n
            self.usage.generated_tokens += sum(g.n_tokens for gs in out for g in gs)
        return out

    def complete(self, messages: list[Message], **kw) -> str:
        return self.generate([messages], **kw)[0][0].text


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class MockClient(LLMClient):
    """``fn(messages, sample_index) -> str``."""

    def __init__(self, fn: Callable[[list[Message], int], str]):
        super().__init__()
        self.fn = fn

    def _generate(self, prompts, n, temperature, max_new_tokens, seed):
        return [[Generation(t := self.fn(p, i), approx_tokens(t)) for i in range(n)] for p in prompts]


_HF_BASES: dict[tuple, dict[str, Any]] = {}


class HFClient(LLMClient):
    """Plain PyTorch inference (transformers + PEFT), no server.

    All HFClients with the same base model share **one** copy of its weights on
    the GPU; LoRA adapters are attached to it by name and switched per call, so
    running many adapters costs one 7B model plus a few MB per adapter.
    """

    def __init__(self, model: str, adapter: str | None = None, dtype: str = "bfloat16",
                 device_map: str = "auto", batch_size: int = 8, load_in_4bit: bool = False):
        super().__init__()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        key = (model, dtype, device_map, load_in_4bit)
        if key not in _HF_BASES:
            from nl2xq.progress import log
            t0 = time.time()
            log.info(f"loading base model {model}" + (" (4-bit)" if load_in_4bit else f" ({dtype})"))
            tok = AutoTokenizer.from_pretrained(model)
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            from nl2xq.training.lora import dtype_kw, quant_kw
            dt = getattr(torch, dtype)
            m = AutoModelForCausalLM.from_pretrained(model, device_map=device_map, **dtype_kw(dt),
                                                     **quant_kw(load_in_4bit, dt))
            _HF_BASES[key] = {"tok": tok, "model": m.eval(), "adapters": set()}
            log.info(f"base model loaded in {time.time() - t0:.0f}s")
        self.base = _HF_BASES[key]
        self.tok = self.base["tok"]
        self.adapter_name: str | None = None
        self.label = Path(str(adapter)).name if adapter else "base model"
        if adapter:
            name = re.sub(r"\W", "_", str(adapter))
            if name not in self.base["adapters"]:
                if not Path(adapter, "adapter_config.json").exists() and Path(adapter).parent.exists():
                    raise FileNotFoundError(f"LoRA adapter {adapter} is not trained yet "
                                            "(see notebooks/training)")
                from peft import PeftModel

                from nl2xq.progress import log
                log.info(f"loading LoRA adapter {adapter}")
                m = self.base["model"]
                if isinstance(m, PeftModel):
                    m.load_adapter(adapter, adapter_name=name)
                else:
                    self.base["model"] = PeftModel.from_pretrained(m, adapter, adapter_name=name).eval()
                self.base["adapters"].add(name)
            self.adapter_name = name
        self.batch_size = batch_size

    @property
    def model(self):
        return self.base["model"]

    def _context(self):
        """Activate this client's adapter (or none) on the shared model."""
        import contextlib
        m = self.model
        if not self.base["adapters"]:
            return contextlib.nullcontext()
        if self.adapter_name is None:
            return m.disable_adapter()
        m.set_adapter(self.adapter_name)
        return contextlib.nullcontext()

    def _generate(self, prompts, n, temperature, max_new_tokens, seed):
        import torch
        if seed is not None:
            torch.manual_seed(seed)
        from nl2xq.progress import Progress
        out: list[list[Generation]] = []
        label = f"generate [{self.label}" + (f", {n} samples each" if n > 1 else "") + "]"
        prog = Progress(len(prompts), label) if len(prompts) > self.batch_size else None
        n_tok, t0 = 0, time.time()
        for i in range(0, len(prompts), self.batch_size):
            chunk = prompts[i:i + self.batch_size]
            texts = [self.tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in chunk]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad(), self._context():
                gen = self.model.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None, top_p=0.95 if temperature > 0 else None,
                    num_return_sequences=n, pad_token_id=self.tok.pad_token_id)
            gen = gen[:, enc["input_ids"].shape[1]:]
            self.usage.prompt_tokens += int(enc["attention_mask"].sum()) * n
            for j in range(len(chunk)):
                gs = []
                for k in range(n):
                    ids = gen[j * n + k]
                    ids = ids[ids != self.tok.pad_token_id]
                    gs.append(Generation(self.tok.decode(ids, skip_special_tokens=True), int(len(ids))))
                    n_tok += int(len(ids))
                out.append(gs)
            if prog:
                rate = n_tok / max(time.time() - t0, 1e-6)
                prog.update(len(chunk), f"{rate:.0f} tokens/s")
        return out


class OpenAICompatClient(LLMClient):
    """OpenAI-compatible chat endpoint (e.g. DeepSeek: base_url
    ``https://api.deepseek.com``, model ``deepseek-reasoner``). The API key is read
    from ``api_key_env``. Responses are cached under ``cache_dir``."""

    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY",
                 cache_dir: str | None = None, max_workers: int = 8, keep_reasoning: bool = True):
        super().__init__()
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get(api_key_env, "missing"))
        self.model = model
        self.cache = Path(cache_dir) if cache_dir else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
        self.max_workers = max_workers
        self.keep_reasoning = keep_reasoning

    def _key(self, p, n, t, m, seed) -> str:
        raw = json.dumps([self.model, p, n, t, m, seed], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _one(self, p: list[Message], n: int, t: float, m: int, seed: int | None) -> list[Generation]:
        key = self._key(p, n, t, m, seed)
        if self.cache and (self.cache / f"{key}.json").exists():
            return [Generation(**g) for g in json.loads((self.cache / f"{key}.json").read_text())]
        kw: dict[str, Any] = {"model": self.model, "messages": p, "n": n, "max_tokens": m}
        if t > 0:
            kw["temperature"] = t
        if seed is not None:
            kw["seed"] = seed
        resp = self.client.chat.completions.create(**kw)
        gens = []
        for ch in resp.choices:
            text = ch.message.content or ""
            reasoning = getattr(ch.message, "reasoning_content", None)
            if self.keep_reasoning and reasoning:
                text = f"<think>{reasoning}</think>\n{text}"
            gens.append(Generation(text, (resp.usage.completion_tokens // max(n, 1)) if resp.usage else approx_tokens(text)))
        if self.cache:
            (self.cache / f"{key}.json").write_text(json.dumps([g.__dict__ for g in gens], ensure_ascii=False))
        return gens

    def _generate(self, prompts, n, temperature, max_new_tokens, seed):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.max_workers) as pool:
            return list(pool.map(lambda p: self._one(p, n, temperature, max_new_tokens, seed), prompts))


def make_client(spec: dict[str, Any]) -> LLMClient:
    """Factory from a config dict: ``{"backend": "hf"|"openai"|"mock", ...}``."""
    spec = dict(spec)
    backend = spec.pop("backend")
    if backend == "hf":
        return HFClient(**spec)
    if backend == "openai":
        # "adapter"/"base_model" are metadata for `nl2xq prepare` (the served LoRA is addressed by "model")
        spec.pop("adapter", None)
        spec.pop("base_model", None)
        return OpenAICompatClient(**spec)
    if backend == "mock":
        # {"backend": "mock", "rules": [[regex, reply], ...], "reply": default}
        import re as _re
        rules = [(_re.compile(r, _re.S), rep) for r, rep in spec.get("rules", [])]
        default = spec.get("reply", "")

        def fn(msgs: list[Message], _i: int) -> str:
            last = msgs[-1]["content"]
            return next((rep for rx, rep in rules if rx.search(last)), default)
        return MockClient(fn)
    raise ValueError(backend)
