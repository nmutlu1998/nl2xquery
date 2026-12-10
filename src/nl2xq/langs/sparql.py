"""SPARQL adapter (optional 4th language, ~50 examples).

* parse: rdflib ``prepareQuery`` when rdflib is installed, otherwise a light
  structural check
* skeleton: IRIs / prefixed names / literals masked, variables renamed
* render: plan -> SPARQL over an RDF schema (classes = entities, datatype
  properties = fields, object properties = relations; ``Schema.namespace`` is the
  base IRI, written with the empty prefix ``:``)
* to_ir: not implemented (the few-shot customizer works without gold plans)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from nl2xq.data.schema import FLAT, GRAPH, Entity, Field, Relation, Schema
from nl2xq.ir.plan import Agg, BoolOp, Cond, Expr, FieldRef, Plan, Pred
from nl2xq.langs.base import Executor, LanguageAdapter, QueryError, UnsupportedQuery, register

_TOK = re.compile(r"""
  (?P<ws>\s+|\#[^\n]*)
| (?P<iri><[^<>\s]*>)
| (?P<str>"(?:[^"\\]|\\.)*"(?:@[\w-]+|\^\^\S+)?|'(?:[^'\\]|\\.)*'(?:@[\w-]+|\^\^\S+)?)
| (?P<var>[?$]\w+)
| (?P<num>-?\d+(?:\.\d+)?)
| (?P<pname>(?:[A-Za-z_][\w-]*)?:[\w-]*(?:\.[\w-]+)*)
| (?P<id>[A-Za-z_]\w*)
| (?P<op>&&|\|\||!=|<=|>=|\^\^|[{}().,;*=<>!+\-/\[\]|^])
""", re.X)
_KW = {"SELECT", "DISTINCT", "WHERE", "FILTER", "OPTIONAL", "UNION", "GROUP", "BY", "ORDER", "ASC",
       "DESC", "LIMIT", "OFFSET", "HAVING", "AS", "COUNT", "SUM", "AVG", "MIN", "MAX", "PREFIX", "BASE",
       "ASK", "CONTAINS", "STRSTARTS", "STRENDS", "REGEX", "LCASE", "UCASE", "STR", "BOUND", "NOT",
       "EXISTS", "IN", "A", "VALUES", "MINUS", "BIND", "LANG", "LANGMATCHES", "YEAR", "DATATYPE", "SAMPLE",
       "GROUP_CONCAT", "TRUE", "FALSE"}


def _tokens(q: str) -> list[tuple[str, str]]:
    out, i = [], 0
    while i < len(q):
        m = _TOK.match(q, i)
        if not m:
            raise QueryError(f"sparql: bad character {q[i]!r} at {i}")
        if m.lastgroup != "ws":
            out.append((m.lastgroup, m.group()))
        i = m.end()
    return out


def parse_sparql(q: str) -> Any:
    try:
        from rdflib.plugins.sparql import prepareQuery
    except ImportError:  # pragma: no cover
        toks = _tokens(q)
        depth = 0
        for k, v in toks:
            depth += v == "{"
            depth -= v == "}"
            if depth < 0:
                raise QueryError("sparql: unbalanced braces")
        if depth or not any(v.upper() in ("SELECT", "ASK") for k, v in toks if k == "id"):
            raise QueryError("sparql: malformed query")
        return toks
    try:
        return prepareQuery(q)
    except Exception as e:  # noqa: BLE001
        raise QueryError(f"sparql: {e}") from e


def sparql_skeleton(q: str) -> str:
    out, varmap = [], {}
    toks = _tokens(q)
    i = 0
    while i < len(toks):
        k, v = toks[i]
        if k == "id" and v.upper() == "PREFIX":      # drop prologue
            i += 3
            continue
        if k == "var":
            varmap.setdefault(v, f"?v{len(varmap) + 1}")
            out.append(varmap[v])
        elif k in ("iri", "pname"):
            out.append("<p>")
        elif k in ("str", "num"):
            prev = out[-1] if out else ""
            out.append("<n>" if prev in ("LIMIT", "OFFSET") else "<v>")
        elif k == "id":
            out.append(v.upper() if v.upper() in _KW else v)
        else:
            out.append(v)
        i += 1
    return " ".join(out)


@register("sparql")
class SPARQLAdapter(LanguageAdapter):
    def parse(self, query: str) -> Any:
        return parse_sparql(query)

    def skeleton(self, query: str) -> str:
        return sparql_skeleton(query)

    def structural_kinds(self, query: str, schema: Schema | None = None) -> set[str]:
        toks = _tokens(query)
        rel_types = {r.type for r in schema.relations} if schema else set()
        # var <pred> var  -> graph step
        for a, b, c in zip(toks, toks[1:], toks[2:]):
            if a[0] == "var" and c[0] == "var" and b[0] in ("pname", "iri"):
                local = re.split(r"[:/#]", b[1].strip("<>"))[-1]
                if not rel_types or local in rel_types:
                    return {GRAPH}
        return {FLAT}

    def to_ir(self, query, schema=None):
        raise UnsupportedQuery("sparql: to_ir not implemented")

    def render(self, plan, schema):
        return render_sparql(plan, schema)


# ================================================================== render
def _lit(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _local(name: str) -> str:
    return ":" + re.sub(r"[^\w-]", "_", name)


def render_sparql(plan: Plan, schema: Schema | None) -> str:
    ns = (schema.namespace if schema else "") or "http://example.org/"
    ents = plan.entities
    ev = {e: f"?e{i}" for i, e in enumerate(ents)}
    triples = [f"{ev[e]} a {_local(e)} ." for e in ents]
    if len(ents) > 1:
        if schema is None:
            raise UnsupportedQuery("sparql render: schema needed for several classes")
        for e in ents[1:]:
            path = schema.relation_path(ents[0], e)
            if path is None:
                raise UnsupportedQuery(f"sparql render: no relation path to {e}")
            cur, curv = ents[0], ev[ents[0]]
            for j, rel in enumerate(path):
                nxt = rel.target if rel.source == cur else rel.source
                nv = ev.get(nxt, f"?h{len(triples)}_{j}")
                s, o = (curv, nv) if rel.source == cur else (nv, curv)
                t = f"{s} {_local(rel.type)} {o} ."
                if t not in triples:
                    triples.append(t)
                cur, curv = nxt, nv
    fvars: dict[str, str] = {}

    def var(r: FieldRef) -> str:
        key = f"{r.entity or ents[0]}.{r.path}"
        if key not in fvars:
            base = ev[r.entity or ents[0]]
            name = "?" + re.sub(r"\W", "_", (f"{r.entity}_" if len(ents) > 1 else "") + r.path)
            subj = base
            segs = r.path.split(".")
            for j, seg in enumerate(segs[:-1]):
                nxt = f"{name}_{j}"
                triples.append(f"{subj} {_local(seg)} {nxt} .")
                subj = nxt
            triples.append(f"{subj} {_local(segs[-1])} {name} .")
            fvars[key] = name
        return fvars[key]

    def ex(e: Expr) -> str:
        if isinstance(e, FieldRef):
            return var(e)
        if e.field is None:
            return "COUNT(*)"
        return f"{e.func}({'DISTINCT ' if e.distinct else ''}{var(e.field)})"

    def cond(c: Cond, top: bool = False) -> str:
        if isinstance(c, Pred):
            if c.op == "notnull":
                ex(c.left)
                return "true"
            if c.op == "null":
                if not top or not isinstance(c.left, FieldRef):
                    raise UnsupportedQuery("sparql: IS NULL inside OR/NOT")
                base = ev[c.left.entity or ents[0]]
                return f"NOT EXISTS {{ {base} {_local(c.left.path.split('.')[0])} ?_null }}"
            lhs = ex(c.left)
            op, v = c.op, c.value
            sv = f"STR({lhs})" if isinstance(v, str) else lhs
            if op in ("eq", "ne", "gt", "gte", "lt", "lte"):
                sym = {"eq": "=", "ne": "!=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}[op]
                return f"{sv} {sym} {_lit(v)}"
            if op in ("in", "nin"):
                strs = any(isinstance(x, str) for x in v)
                lhs2 = f"STR({lhs})" if strs else lhs
                return f"{lhs2} {'NOT IN' if op == 'nin' else 'IN'} ({', '.join(_lit(x) for x in v)})"
            if op == "contains":
                return f"CONTAINS(LCASE(STR({lhs})), LCASE({_lit(v)}))"
            if op == "startswith":
                return f"STRSTARTS(LCASE(STR({lhs})), LCASE({_lit(v)}))"
            if op == "endswith":
                return f"STRENDS(LCASE(STR({lhs})), LCASE({_lit(v)}))"
            if op == "regex":
                return f'REGEX(STR({lhs}), {_lit(v)}, "i")'
            raise UnsupportedQuery(op)
        if c.op == "NOT":
            return f"!({cond(c.args[0])})"
        if c.op == "AND":
            return " && ".join(f"({cond(a, top)})" for a in c.args)
        return " || ".join(f"({cond(a)})" for a in c.args)

    filters = []
    if plan.where is not None:
        parts = plan.where.args if isinstance(plan.where, BoolOp) and plan.where.op == "AND" else [plan.where]
        for p in parts:
            f = cond(p, top=True)
            if f != "true":
                filters.append(f if f.startswith("NOT EXISTS") else f"({f})")
    aliases: dict[str, str] = {}
    sel_items = []
    for e in plan.select:
        if isinstance(e, FieldRef):
            sel_items.append(var(e))
        else:
            a = "?" + ("count" if e.field is None else f"{e.func.lower()}_{re.sub(r'\W', '_', e.field.path)}".replace(".", "_"))
            aliases[repr(e)] = a
            sel_items.append(f"({ex(e)} AS {a})")
    if not plan.select:
        sel_items = [ev[ents[0]]]
    group = " ".join(var(g) for g in plan.group_by)
    having = ""
    if plan.having is not None:
        having = cond(plan.having)
    order = []
    for o in plan.order_by:
        expr = aliases.get(repr(o.expr)) or ex(o.expr)
        order.append(f"DESC({expr})" if o.desc else f"ASC({expr})")
    body = "\n  ".join(triples + [f"FILTER {f}" for f in filters])
    q = f"PREFIX : <{ns}>\nSELECT {'DISTINCT ' if plan.distinct else ''}{' '.join(sel_items)}\nWHERE {{\n  {body}\n}}"
    if group:
        q += f"\nGROUP BY {group}"
    if having:
        q += f"\nHAVING ({having})"
    if order:
        q += "\nORDER BY " + " ".join(order)
    if plan.limit is not None:
        q += f"\nLIMIT {plan.limit}"
    if plan.offset:
        q += f"\nOFFSET {plan.offset}"
    return q


# ===================================================== schema + executor
def schema_from_graph(db_id: str, graph: Any, namespace: str) -> Schema:
    """Infer classes / datatype properties / object properties from an rdflib graph."""
    from rdflib import RDF, Literal, URIRef

    def local(u: Any) -> str:
        return re.split(r"[/#]", str(u))[-1]

    s = Schema(db_id, namespace=namespace)
    types: dict[Any, set[str]] = {}
    for subj, _, cls in graph.triples((None, RDF.type, None)):
        types.setdefault(subj, set()).add(local(cls))
        s.entities.setdefault(local(cls), Entity(local(cls)))
    seen_rel = set()
    for subj, pred, obj in graph:
        if pred == RDF.type or subj not in types:
            continue
        for c in types[subj]:
            if isinstance(obj, Literal):
                dt = obj.toPython()
                s.entities[c].add(Field(local(pred), "number" if isinstance(dt, (int, float)) else "string"))
            elif isinstance(obj, URIRef) and obj in types:
                for c2 in types[obj]:
                    key = (local(pred), c, c2)
                    if key not in seen_rel:
                        seen_rel.add(key)
                        s.relations.append(Relation(local(pred), c, c2))
    return s


class RDFLibExecutor(Executor):
    """``graphs``: a directory containing ``<db_id>.ttl`` (or .nt/.rdf) files, or
    a mapping ``{db_id: path}``."""

    def __init__(self, graphs: str | dict[str, str], max_rows: int = 10000):
        self.paths = graphs
        self.max_rows = max_rows
        self._g: dict[str, Any] = {}

    def graph(self, db_id: str):
        if db_id not in self._g:
            from rdflib import Graph
            if isinstance(self.paths, dict):
                p = Path(self.paths[db_id])
            else:
                cands = [p for p in Path(self.paths).glob(f"{db_id}.*")]
                if not cands:
                    raise QueryError(f"sparql: no graph file for {db_id}")
                p = cands[0]
            g = Graph()
            g.parse(str(p))
            self._g[db_id] = g
        return self._g[db_id]

    def execute(self, query: str, db_id: str) -> list[dict[str, Any]]:
        try:
            res = self.graph(db_id).query(query)
            if res.type == "ASK":
                return [{"ask": bool(res.askAnswer)}]
            rows = []
            for r in res:
                rows.append({str(v): (x.toPython() if hasattr(x, "toPython") else x)
                             for v, x in zip(res.vars, r)})
                if len(rows) >= self.max_rows:
                    break
            return rows
        except QueryError:
            raise
        except Exception as e:  # noqa: BLE001
            raise QueryError(f"sparql execution failed: {e}") from e
