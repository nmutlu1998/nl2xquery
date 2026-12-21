"""The in-process PyTorch backend shares one base model across adapters, and
``backend_override`` turns the served-model configs into in-process clients."""
import contextlib
import sys
import types

import pytest

from nl2xq.experiments.runner import Context


class _FakePeft:
    def __init__(self, base, adapter, adapter_name):
        self.base, self.loaded, self.active, self.disabled = base, {adapter_name: adapter}, adapter_name, False

    @classmethod
    def from_pretrained(cls, base, adapter, adapter_name):
        return cls(base, adapter, adapter_name)

    def load_adapter(self, adapter, adapter_name):
        self.loaded[adapter_name] = adapter

    def set_adapter(self, name):
        self.active = name

    @contextlib.contextmanager
    def disable_adapter(self):
        self.disabled = True
        yield
        self.disabled = False

    def eval(self):
        return self


def test_hf_clients_share_one_base_model(monkeypatch, tmp_path):
    loads = []

    class AutoModelForCausalLM:
        @staticmethod
        def from_pretrained(name, **kw):
            loads.append(name)
            return types.SimpleNamespace(eval=lambda: "BASE")

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name):
            return types.SimpleNamespace(padding_side="right", pad_token="<pad>")

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(bfloat16="bf16"))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoModelForCausalLM=AutoModelForCausalLM, AutoTokenizer=AutoTokenizer))
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=_FakePeft))
    from nl2xq.llm import client as cl
    monkeypatch.setattr(cl, "_HF_BASES", {})
    plain = cl.HFClient("qwen")
    monkeypatch.chdir(tmp_path)
    for n in ("direct_k50_s0", "cust_k50_s0"):                  # trained adapters on disk
        (tmp_path / "adapters/mql" / n).mkdir(parents=True)
        (tmp_path / "adapters/mql" / n / "adapter_config.json").write_text("{}")
    a = cl.HFClient("qwen", adapter="adapters/mql/direct_k50_s0")
    b = cl.HFClient("qwen", adapter="adapters/mql/cust_k50_s0")
    a2 = cl.HFClient("qwen", adapter="adapters/mql/direct_k50_s0")
    assert loads == ["qwen"]                                   # one copy of the weights
    assert isinstance(plain.model, _FakePeft) and plain.model is b.model
    assert set(plain.model.loaded) == {a.adapter_name, b.adapter_name} and a2.adapter_name == a.adapter_name
    with a._context():
        assert plain.model.active == a.adapter_name
    with plain._context():                                     # base model: adapters disabled
        assert plain.model.disabled
    assert not plain.model.disabled


def test_backend_override_maps_served_clients(tmp_path):
    ctx = Context.__new__(Context)
    ctx.cfg, ctx.base = {"backend_override": "hf", "backend_options": {"batch_size": 16}}, tmp_path
    served = {"backend": "openai", "model": "mql_direct_k50_s0", "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
              "adapter": "adapters/mql/direct_k50_s0", "base_url": "http://localhost:8000/v1"}
    assert ctx._local(served) == {"backend": "hf", "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
                                  "adapter": str(tmp_path / "adapters/mql/direct_k50_s0"), "batch_size": 16}
    base = {"backend": "openai", "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
            "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct"}
    assert ctx._local(base) == {"backend": "hf", "model": "Qwen/Qwen2.5-Coder-7B-Instruct", "batch_size": 16}
    deepseek = {"backend": "openai", "model": "deepseek-chat", "base_url": "https://api.deepseek.com"}
    assert ctx._local(deepseek) == deepseek                    # external API untouched


def test_quant_kw():
    from nl2xq.training.lora import LoRAConfig, quant_kw
    assert quant_kw(False, None) == {}
    assert LoRAConfig(base_model="m", train_file="t", output_dir="o").load_in_4bit is False
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    try:
        kw = quant_kw(True, torch.bfloat16)
    except ImportError:   # bitsandbytes missing on a CPU-only machine
        pytest.skip("bitsandbytes not installed")
    q = kw["quantization_config"]
    assert isinstance(q, transformers.BitsAndBytesConfig) and q.load_in_4bit


def test_missing_local_adapter_is_reported(monkeypatch, tmp_path):
    import nl2xq.llm.client as cl
    monkeypatch.setitem(cl._HF_BASES, ("qwen", "bfloat16", "auto", False),
                        {"tok": None, "model": None, "adapters": set()})
    monkeypatch.chdir(tmp_path)
    with pytest.raises(cl.AdapterMissing):
        cl.HFClient("qwen", adapter="adapters/mql/cust_k50_s0")


def test_oom_halves_batch_then_samples(monkeypatch):
    """CUDA out-of-memory: retry with fewer prompts, then fewer samples; the run goes on."""
    torch = pytest.importorskip("torch")
    import nl2xq.llm.client as cl
    c = cl.HFClient.__new__(cl.HFClient)
    cl.LLMClient.__init__(c)
    c.batch_size = 8
    seen = []

    def fake(chunk, n, temperature, max_new_tokens):
        seen.append((len(chunk), n))
        if len(chunk) * n > 4:
            raise torch.cuda.OutOfMemoryError("fake")
        return [[cl.Generation(f"{p}-{i}", 1) for i in range(n)] for p in chunk]
    monkeypatch.setattr(c, "_gen_chunk", fake)
    monkeypatch.setattr(cl, "_free_cuda", lambda: None)
    out = c._generate([f"p{i}" for i in range(8)], 1, 0.0, 16, None)
    assert [g[0].text for g in out] == [f"p{i}-0" for i in range(8)] and c.batch_size == 4
    out = c._generate(["q"], 6, 0.7, 16, None)              # 1 prompt x 6 samples -> 3 + 3
    assert len(out) == 1 and len(out[0]) == 6


def test_env_overrides_every_hf_client(monkeypatch):
    import nl2xq.llm.client as cl
    monkeypatch.setenv("NL2XQ_LOAD_IN_4BIT", "1")
    monkeypatch.setenv("NL2XQ_BATCH_SIZE", "2")
    s = cl.hf_env_overrides({"model": "m", "batch_size": 8})
    assert s == {"model": "m", "batch_size": 2, "load_in_4bit": True}
    monkeypatch.setenv("NL2XQ_LOAD_IN_4BIT", "")
    monkeypatch.delenv("NL2XQ_BATCH_SIZE")
    assert cl.hf_env_overrides({"model": "m", "load_in_4bit": False}) == {"model": "m", "load_in_4bit": False}
