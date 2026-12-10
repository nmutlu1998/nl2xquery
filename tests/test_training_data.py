from nl2xq.data.examples import Example
from nl2xq.training.lora import Collator, tokenize_record
from nl2xq.training.sft_data import customizer_records, direct_records, planner_records


class CharTok:
    eos_token = "#"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        s = "".join(f"<{m['role']}>{m['content']}" for m in msgs)
        return s + ("<assistant>" if add_generation_prompt else "#")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_loss_only_on_answer(graph_schema):
    e = Example("1", "How many movies?", "MATCH (m:Movie) RETURN count(*)", "cypher", "movies",
                {"gold_plan": "FROM Movie\nSELECT COUNT(*)", "cot": "Count all movies."})
    for recs in (direct_records([e], {"movies": graph_schema}),
                 planner_records([e], {"movies": graph_schema}),
                 customizer_records([e], {"movies": graph_schema})):
        f = tokenize_record(CharTok(), recs[0], 10_000)
        answer = "".join(chr(t) for t, l in zip(f["input_ids"], f["labels"]) if l != -100)
        assert answer == recs[0]["messages"][-1]["content"] + "#"
    assert planner_records([e], {})[0]["messages"][-1]["content"].startswith("<think>Count all movies.</think>")


def test_truncation_and_collator(graph_schema):
    e = Example("1", "q", "MATCH (m) RETURN m", "cypher", "movies")
    rec = direct_records([e], {"movies": graph_schema})[0]
    assert tokenize_record(CharTok(), rec, 50) is None
