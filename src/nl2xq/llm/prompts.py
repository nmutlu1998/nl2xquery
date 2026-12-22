"""Prompt builders and output extractors for all methods.

Keeping every prompt here makes the ablations comparable: the baselines and the
two-stage method share the schema rendering and the output conventions.
"""
from __future__ import annotations

import json
import re
from typing import Iterable

from nl2xq.data.schema import Schema
from nl2xq.ir.grammar import __doc__ as GRAMMAR_DOC
from nl2xq.llm.client import Message

LANG = {
    "mql": ("MongoDB query (mongo shell syntax)",
            "Write one mongo-shell statement starting with db.<collection>. Use find(...) "
            "(optionally .sort/.skip/.limit), countDocuments(...), distinct(...) or aggregate([...])."),
    "cypher": ("Neo4j Cypher query", "Write one read-only Cypher query."),
    "es": ("Elasticsearch Query DSL request",
           "Write the request in Kibana console format: first line `GET <index>/_search` "
           "(or `_count`), then the JSON body."),
    "sql": ("SQL query (SQLite)", "Write one SQLite SELECT statement."),
    "sparql": ("SPARQL query", "Write one SPARQL SELECT query with the given prefixes."),
}

def _plan_spec(doc: str) -> str:
    """The grammar block of ``nl2xq.ir.grammar``'s docstring, without the
    developer prose around it, plus the two rules the model needs."""
    lines = doc.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("FROM <entity>"))
    end = next(i for i, l in enumerate(lines) if l.strip().startswith("<value>"))
    body = "\n".join(l[4:] if l.startswith("    ") else l for l in lines[start:end + 1] if l.strip())
    return ("Plan language (one clause per line, in this order):\n" + body + "\n"
            "In multi-entity plans prefix every reference with its entity. "
            "An alias from AS may be used in HAVING and ORDER BY.")


PLAN_SPEC = _plan_spec(GRAMMAR_DOC or "")


def fence(text: str, lang: str = "") -> str:
    return f"```{lang}\n{text}\n```"


def schema_text(schema: Schema | None, with_types: bool = True) -> str:
    return schema.to_prompt(with_types) if schema is not None else "(schema not available)"


def sql_view(schema: Schema) -> str:
    """Relational view of a document / graph schema for the SQL-pivot baseline.
    Embedded paths become dotted columns; relationships become join hints."""
    lines = []
    for e in schema.entities.values():
        cols = ", ".join(f'"{f.path}"' if "." in f.path else f.path for f in e.fields.values())
        lines.append(f"CREATE TABLE {e.name} ({cols});")
    for r in schema.relations:
        lines.append(f"-- {r.source} {r.type} {r.target} (join {r.source} with {r.target})")
    for a, b in schema.foreign_keys:
        lines.append(f"-- {a} references {b}")
    return "\n".join(lines)


# ======================================================== direct generation
def direct_prompt(question: str, schema: Schema | None, language: str,
                  shots: Iterable[tuple[str, str]] = ()) -> list[Message]:
    name, rule = LANG[language]
    sys = (f"You translate natural-language questions into a {name}. {rule} "
           "Answer with the query only, inside a code block.")
    msgs: list[Message] = [{"role": "system", "content": sys}]
    for q, a in shots:
        msgs.append({"role": "user", "content": f"Schema:\n{schema_text(schema)}\n\nQuestion: {q}"})
        msgs.append({"role": "assistant", "content": fence(a)})
    msgs.append({"role": "user", "content": f"Schema:\n{schema_text(schema)}\n\nQuestion: {question}"})
    return msgs


def sql_pivot_prompt(question: str, schema: Schema, shots: Iterable[tuple[str, str, str]] = ()) -> list[Message]:
    """``shots``: (question, sql_schema_text, sql)."""
    msgs: list[Message] = [{"role": "system", "content":
                            "Translate the question into one SQLite SELECT query over the given tables. "
                            "Columns with dots are ordinary column names and must be double-quoted. "
                            "Answer with the SQL only, inside a code block."}]
    for q, sch, sql in shots:
        msgs.append({"role": "user", "content": f"Tables:\n{sch}\n\nQuestion: {q}"})
        msgs.append({"role": "assistant", "content": fence(sql, "sql")})
    msgs.append({"role": "user", "content": f"Tables:\n{sql_view(schema)}\n\nQuestion: {question}"})
    return msgs


# ================================================================== planner
PLANNER_SYSTEM = (
    "You are an expert SQL analyst. Given a question and a database schema, write the intent "
    "plan of the query in the plan language below. The plan states WHAT is asked (entities, "
    "filters, grouping/aggregation, ordering, top-k, projection) using logical field paths; "
    "never describe joins, embedded documents, arrays or graph traversals.\n\n" + PLAN_SPEC)


def planner_prompt(question: str, schema: Schema | None, cot: bool = True,
                   shots: Iterable[tuple[str, str]] = ()) -> list[Message]:
    tail = ("First reason briefly inside <think>...</think>, one line per heading: Entities, Filtering, "
            "Projection, Aggregation, Relationships, Ordering/limiting (write `none` when a heading does "
            "not apply); then output the plan after the line `PLAN:`."
            if cot else "Output only the plan after the line `PLAN:`.")
    msgs: list[Message] = [{"role": "system", "content": PLANNER_SYSTEM + "\n\n" + tail}]
    for q, plan in shots:
        msgs.append({"role": "user", "content": f"Schema:\n{schema_text(schema, False)}\n\nQuestion: {q}"})
        msgs.append({"role": "assistant", "content": f"PLAN:\n{plan}"})
    msgs.append({"role": "user", "content": f"Schema:\n{schema_text(schema, False)}\n\nQuestion: {question}"})
    return msgs


def planner_target(plan_text: str, cot: str | None) -> str:
    return (f"<think>{cot.strip()}</think>\n" if cot else "") + "PLAN:\n" + plan_text


def cot_request(question: str, schema_txt: str, sql: str, plan_text: str) -> list[Message]:
    """Prompt for a teacher model (DeepSeek) to write a reasoning trace that
    *derives* the given plan from the question (rationalisation, not free
    generation, so the trace is consistent with the gold plan)."""
    return [
        {"role": "system", "content": "You write short, faithful reasoning traces for training a query planner."},
        {"role": "user", "content":
            f"Schema:\n{schema_txt}\n\nQuestion: {question}\n\nGold SQL: {sql}\n\nGold intent plan:\n{plan_text}\n\n"
            "Write 3-8 sentences of step-by-step reasoning that a planner would follow to get from the "
            "question to this plan: identify the target entity/entities, each filter and its value, "
            "grouping and aggregation, ordering and the number of results. Mention phrases of the "
            "question that justify each step. Do not mention SQL syntax, joins or the existence of a "
            "gold answer. Output only the reasoning."},
    ]


# =============================================================== customizer
def customizer_prompt(question: str, schema: Schema | None, plan_text: str, language: str,
                      templates: Iterable[tuple[str, str, str, str]] = (),
                      shots: Iterable[tuple[str, str, str]] = (), show_plan: bool = True) -> list[Message]:
    """``templates``: (skeleton, exemplar question, exemplar plan, exemplar query);
    ``shots``: (question, plan, query) used as chat turns. ``show_plan=False``
    drops every plan (the question's and the exemplars'): same prompt, no plan."""
    name, rule = LANG[language]
    if show_plan:
        sys = (f"You turn an intent plan into a {name}. {rule} The plan fixes the intent "
               "(filters, aggregation, ordering, top-k); you decide how to reach the data in this "
               "database (arrays, embedded/nested objects, text vs keyword fields, relationships). "
               "Answer with the query only, inside a code block.")
    else:
        sys = (f"You turn a question into a {name}. {rule} You decide the intent (filters, aggregation, "
               "ordering, top-k) and how to reach the data in this database (arrays, embedded/nested "
               "objects, text vs keyword fields, relationships). Answer with the query only, inside a code block.")
    msgs: list[Message] = [{"role": "system", "content": sys}]
    for q, p, a in shots:
        msgs.append({"role": "user", "content": _cust_user(q, schema, p if show_plan else None, [])})
        msgs.append({"role": "assistant", "content": fence(a)})
    tpl = list(templates) if show_plan else [(sk, eq, "", ex) for sk, eq, _, ex in templates]
    msgs.append({"role": "user", "content": _cust_user(question, schema, plan_text if show_plan else None, tpl)})
    return msgs


def _cust_user(q: str, schema: Schema | None, plan: str | None, templates: list) -> str:
    s = f"Schema (with field types):\n{schema_text(schema)}\n\n"
    if templates:
        s += ("Relevant query patterns for this kind of plan:\n" if plan is not None
              else "Example questions with their queries:\n")
        for i, (sk, eq, ep, ex) in enumerate(templates, 1):
            s += f"[{i}] " + (f"pattern: {sk}\n    " if sk else "") + f"question: {eq}\n"
            if ep:
                s += "    plan: " + ep.replace("\n", " | ") + "\n"
            s += f"    query: {ex}\n"
        s += "\n"
    s += f"Question: {q}"
    return s + (f"\n\nPlan:\n{plan}" if plan is not None else "")


# ================================================================ extraction
_FENCE = re.compile(r"```[\w-]*\n?(.*?)```", re.S)


def strip_think(text: str) -> tuple[str, str]:
    m = re.search(r"<think>(.*?)</think>", text, re.S)
    if m:
        return text[m.end():].strip(), m.group(1).strip()
    if "</think>" in text:
        a, b = text.split("</think>", 1)
        return b.strip(), a.replace("<think>", "").strip()
    return text.strip(), ""


def extract_plan_text(text: str) -> str:
    body, _ = strip_think(text)
    if "PLAN:" in body:
        body = body.split("PLAN:", 1)[1]
    m = _FENCE.search(body)
    return (m.group(1) if m else body).strip()


def extract_query(text: str, language: str) -> str:
    body, _ = strip_think(text)
    m = _FENCE.search(body)
    q = (m.group(1) if m else body).strip()
    if language == "mql":
        i = q.find("db.")
        if i > 0:
            q = q[i:]
        q = q.split("\n\n")[0] if q.count("db.") > 1 else q
    elif language == "es":
        g = re.search(r"(?m)^(GET|POST)\s", q)
        if g:
            q = q[g.start():]
        elif "{" in q:
            q = q[q.find("{"):]
        # trailing prose after the JSON body
        depth, end = 0, None
        start = q.find("{")
        for i in range(start, len(q)) if start >= 0 else []:
            if q[i] == "{":
                depth += 1
            elif q[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end:
            q = q[:end]
    elif language in ("cypher", "sql", "sparql"):
        kw = {"cypher": r"(?i)\b(MATCH|OPTIONAL MATCH|WITH|CALL|UNWIND)\b",
              "sql": r"(?i)\bSELECT\b", "sparql": r"(?i)\b(PREFIX|SELECT)\b"}[language]
        g = re.search(kw, q)
        if g:
            q = q[g.start():]
    return q.strip().rstrip(";").strip()


def to_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
