"""Textual grammar of the intent plan.

The planner LLM emits this text; it is SQL-flavoured on purpose (the planner is
an SQL expert) but contains no joins / access paths.  Clause order is free when
parsing; printing uses the canonical logical order::

    FROM <entity> [, <entity> ...]
    WHERE <cond>
    GROUP BY <ref> [, <ref> ...]
    HAVING <cond>
    SELECT [DISTINCT] * | <expr> [AS <alias>] [, ...]
    ORDER BY <expr> [ASC|DESC] [, ...]
    LIMIT <int>
    OFFSET <int>

    <expr>  := <ref> | COUNT(*) | <AGG>([DISTINCT] <ref>)       AGG in COUNT SUM AVG MIN MAX
    <ref>   := [<Entity>.]<seg>(.<seg>)*   seg = identifier | `quoted name`
    <cond>  := <cond> OR <cond> | <cond> AND <cond> | NOT <cond> | ( <cond> ) | <pred>
    <pred>  := <expr> (= | != | > | >= | < | <=) <value>
             | <expr> [NOT] IN [<value>, ...]
             | <expr> (CONTAINS | STARTS WITH | ENDS WITH | MATCHES) "<string>"
             | <expr> IS [NOT] NULL
    <value> := "string" | number | true | false | null | [<value>, ...]

In multi-entity plans every reference is prefixed with its entity.  Aliases
from ``AS`` can be used in HAVING / ORDER BY and are resolved while parsing.
"""
from __future__ import annotations

import json
import re
from typing import Any

from nl2xq.ir.plan import (AGG_FUNCS, OPS, UNARY_OPS, Agg, BoolOp, Cond, Expr, FieldRef,
                           OrderItem, Plan, Pred)


class PlanSyntaxError(ValueError):
    pass


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")


# ================================================================ printing
def _seg(s: str) -> str:
    return s if _IDENT_RE.match(s) and s.upper() not in _KEYWORDS else f"`{s}`"


def print_ref(r: FieldRef, qualify: bool) -> str:
    segs = r.path.split(".")
    if any(not s for s in segs):          # literal dots in a column name (WikiSQL "No.")
        path = f"`{r.path}`"
    else:
        path = ".".join(_seg(s) for s in segs)
    if qualify and r.entity:
        return f"{_seg(r.entity)}.{path}"
    return path


def print_expr(e: Expr, qualify: bool) -> str:
    if isinstance(e, FieldRef):
        return print_ref(e, qualify)
    if e.field is None:
        return f"{e.func}(*)"
    return f"{e.func}({'DISTINCT ' if e.distinct else ''}{print_ref(e.field, qualify)})"


def print_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(print_value(x) for x in v) + "]"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, (int, float)):
        return repr(v)
    if hasattr(v, "isoformat"):
        return json.dumps(v.isoformat())
    if isinstance(v, re.Pattern):
        return json.dumps(v.pattern)
    return json.dumps(str(v), ensure_ascii=False)


def print_cond(c: Cond, qualify: bool, parent: str | None = None) -> str:
    if isinstance(c, Pred):
        lhs = print_expr(c.left, qualify)
        if c.op in UNARY_OPS:
            return f"{lhs} {OPS[c.op]}"
        return f"{lhs} {OPS[c.op]} {print_value(c.value)}"
    if c.op == "NOT":
        inner = print_cond(c.args[0], qualify, "NOT")
        return f"NOT {inner}"
    s = f" {c.op} ".join(print_cond(a, qualify, c.op) for a in c.args)
    return f"({s})" if parent is not None else s


def print_plan(p: Plan) -> str:
    q = len(p.entities) > 1
    lines = ["FROM " + ", ".join(_seg(e) for e in p.entities)]
    if p.where is not None:
        lines.append("WHERE " + print_cond(p.where, q))
    if p.group_by:
        lines.append("GROUP BY " + ", ".join(print_ref(g, q) for g in p.group_by))
    if p.having is not None:
        lines.append("HAVING " + print_cond(p.having, q))
    sel = ", ".join(print_expr(e, q) for e in p.select) if p.select else "*"
    lines.append("SELECT " + ("DISTINCT " if p.distinct else "") + sel)
    if p.order_by:
        lines.append("ORDER BY " + ", ".join(
            f"{print_expr(o.expr, q)} {'DESC' if o.desc else 'ASC'}" for o in p.order_by))
    if p.limit is not None:
        lines.append(f"LIMIT {p.limit}")
    if p.offset:
        lines.append(f"OFFSET {p.offset}")
    return "\n".join(lines)


# ================================================================= parsing
_KEYWORDS = {"FROM", "WHERE", "GROUP", "BY", "HAVING", "SELECT", "DISTINCT", "ORDER", "ASC", "DESC",
             "LIMIT", "OFFSET", "AND", "OR", "NOT", "IN", "IS", "NULL", "AS", "CONTAINS", "STARTS",
             "ENDS", "WITH", "MATCHES", "TRUE", "FALSE", *AGG_FUNCS}
_CLAUSES = {"FROM", "WHERE", "GROUP", "HAVING", "SELECT", "ORDER", "LIMIT", "OFFSET"}
_TOK = re.compile(r"""
  (?P<ws>\s+)
| (?P<str>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')
| (?P<bt>`[^`]*`)
| (?P<num>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
| (?P<id>[A-Za-z_][A-Za-z0-9_$]*)
| (?P<op>>=|<=|!=|<>|==|[=<>(),.\[\]*])
""", re.X)


def _tokens(text: str) -> list[tuple[str, str]]:
    out, i = [], 0
    while i < len(text):
        m = _TOK.match(text, i)
        if not m:
            raise PlanSyntaxError(f"bad character {text[i]!r} at {i}")
        if m.lastgroup != "ws":
            out.append((m.lastgroup, m.group()))
        i = m.end()
    out.append(("eof", ""))
    return out


class _P:
    def __init__(self, text: str):
        self.t = _tokens(text)
        self.i = 0

    def peek(self, k: int = 0) -> tuple[str, str]:
        return self.t[min(self.i + k, len(self.t) - 1)]

    def kw(self, *words: str) -> bool:
        k, v = self.peek()
        return k == "id" and v.upper() in words

    def eat_kw(self, w: str) -> bool:
        if self.kw(w):
            self.i += 1
            return True
        return False

    def need_kw(self, w: str) -> None:
        if not self.eat_kw(w):
            raise PlanSyntaxError(f"expected {w}, got {self.peek()[1]!r}")

    def op(self, o: str) -> bool:
        return self.peek() == ("op", o)

    def eat_op(self, o: str) -> bool:
        if self.op(o):
            self.i += 1
            return True
        return False

    def need_op(self, o: str) -> None:
        if not self.eat_op(o):
            raise PlanSyntaxError(f"expected {o!r}, got {self.peek()[1]!r}")

    # ------------------------------------------------------------------
    def segment(self) -> str:
        k, v = self.peek()
        if k == "id":
            self.i += 1
            return v
        if k == "bt":
            self.i += 1
            return v[1:-1]
        raise PlanSyntaxError(f"expected name, got {v!r}")

    def ref(self) -> FieldRef:
        segs = [self.segment()]
        while self.op(".") and self.peek(1)[0] in ("id", "bt"):
            self.i += 1
            segs.append(self.segment())
        return FieldRef(None, ".".join(segs))

    def expr(self) -> Expr:
        if self.kw(*AGG_FUNCS) and self.peek(1) == ("op", "("):
            func = self.peek()[1].upper()
            self.i += 2
            distinct = self.eat_kw("DISTINCT")
            if self.eat_op("*"):
                f = None
            else:
                f = self.ref()
            self.need_op(")")
            if func != "COUNT" and f is None:
                raise PlanSyntaxError(f"{func}(*) is not allowed")
            return Agg(func, f, distinct)
        return self.ref()

    def value(self) -> Any:
        k, v = self.peek()
        if k == "str":
            self.i += 1
            if v.startswith("'"):
                v = '"' + v[1:-1].replace('\\"', '"').replace('"', '\\"') + '"'
            return json.loads(v)
        if k == "num":
            self.i += 1
            return float(v) if any(c in v for c in ".eE") else int(v)
        if k == "id" and v.upper() in ("TRUE", "FALSE", "NULL"):
            self.i += 1
            return {"TRUE": True, "FALSE": False, "NULL": None}[v.upper()]
        if self.eat_op("["):
            out = []
            while not self.op("]"):
                out.append(self.value())
                if not self.eat_op(","):
                    break
            self.need_op("]")
            return out
        if self.eat_op("("):   # SQL-style IN (a, b)
            out = []
            while not self.op(")"):
                out.append(self.value())
                if not self.eat_op(","):
                    break
            self.need_op(")")
            return out
        raise PlanSyntaxError(f"expected value, got {v!r}")

    def cond(self) -> Cond:
        a = self.conj()
        args = [a]
        while self.eat_kw("OR"):
            args.append(self.conj())
        return args[0] if len(args) == 1 else BoolOp("OR", args)

    def conj(self) -> Cond:
        args = [self.neg()]
        while self.eat_kw("AND"):
            args.append(self.neg())
        return args[0] if len(args) == 1 else BoolOp("AND", args)

    def neg(self) -> Cond:
        if self.eat_kw("NOT"):
            return BoolOp("NOT", [self.neg()])
        if self.op("("):
            save = self.i
            self.i += 1
            try:
                c = self.cond()
                self.need_op(")")
                return c
            except PlanSyntaxError:
                self.i = save
        return self.pred()

    def pred(self) -> Pred:
        left = self.expr()
        k, v = self.peek()
        if k == "op" and v in ("=", "==", "!=", "<>", ">", ">=", "<", "<="):
            self.i += 1
            op = {"=": "eq", "==": "eq", "!=": "ne", "<>": "ne", ">": "gt", ">=": "gte",
                  "<": "lt", "<=": "lte"}[v]
            return Pred(left, op, self.value())
        if self.eat_kw("IS"):
            neg = self.eat_kw("NOT")
            self.need_kw("NULL")
            return Pred(left, "notnull" if neg else "null")
        if self.kw("NOT") and self.peek(1)[1].upper() == "IN":
            self.i += 2
            return Pred(left, "nin", _as_list(self.value()))
        if self.eat_kw("IN"):
            return Pred(left, "in", _as_list(self.value()))
        if self.eat_kw("CONTAINS"):
            return Pred(left, "contains", self.value())
        if self.eat_kw("MATCHES"):
            return Pred(left, "regex", self.value())
        if self.kw("STARTS", "ENDS"):
            w = self.peek()[1].upper()
            self.i += 1
            self.need_kw("WITH")
            return Pred(left, "startswith" if w == "STARTS" else "endswith", self.value())
        raise PlanSyntaxError(f"expected comparison after {left}, got {v!r}")


def _as_list(v: Any) -> list:
    return v if isinstance(v, list) else [v]


def parse_plan(text: str) -> Plan:
    """Parse plan text. Tolerates surrounding prose/code fences produced by LLMs:
    parsing starts at the first ``FROM`` line."""
    text = text.strip()
    m = re.search(r"(?im)^\s*FROM\s", text)
    if m:
        text = text[m.start():]
    text = re.split(r"```", text)[0]
    p = _P(text)
    plan = Plan(entities=[])
    aliases: dict[str, Expr] = {}
    seen: set[str] = set()
    while p.peek()[0] != "eof":
        if not p.kw(*_CLAUSES):
            raise PlanSyntaxError(f"expected clause keyword, got {p.peek()[1]!r}")
        c = p.peek()[1].upper()
        if c in seen:
            raise PlanSyntaxError(f"duplicate clause {c}")
        seen.add(c)
        p.i += 1
        if c == "FROM":
            plan.entities.append(p.segment())
            while p.eat_op(","):
                plan.entities.append(p.segment())
        elif c == "WHERE":
            plan.where = p.cond()
        elif c == "GROUP":
            p.need_kw("BY")
            plan.group_by.append(p.ref())
            while p.eat_op(","):
                plan.group_by.append(p.ref())
        elif c == "HAVING":
            plan.having = p.cond()
        elif c == "SELECT":
            plan.distinct = p.eat_kw("DISTINCT")
            if p.eat_op("*"):
                continue
            while True:
                e = p.expr()
                if p.eat_kw("AS"):
                    aliases[p.segment()] = e
                plan.select.append(e)
                if not p.eat_op(","):
                    break
        elif c == "ORDER":
            p.need_kw("BY")
            while True:
                e = p.expr()
                desc = False
                if p.eat_kw("DESC"):
                    desc = True
                else:
                    p.eat_kw("ASC")
                plan.order_by.append(OrderItem(e, desc))
                if not p.eat_op(","):
                    break
        elif c in ("LIMIT", "OFFSET"):
            k, v = p.peek()
            if k != "num" or not v.lstrip("-").isdigit():
                raise PlanSyntaxError(f"{c} needs an integer")
            p.i += 1
            setattr(plan, c.lower(), int(v))
    if not plan.entities:
        raise PlanSyntaxError("missing FROM")
    return _resolve(plan, aliases)


def _resolve(plan: Plan, aliases: dict[str, Expr]) -> Plan:
    ents = {e.lower(): e for e in plan.entities}
    multi = len(plan.entities) > 1

    def ref(r: FieldRef, use_alias: bool = True) -> Expr:
        if use_alias and r.entity is None and r.path in aliases:
            a = aliases[r.path]
            if isinstance(a, FieldRef):
                return ref(a, False)
            return Agg(a.func, ref(a.field, False) if a.field else None, a.distinct)  # type: ignore[arg-type]
        head, _, rest = r.path.partition(".")
        if rest and head.lower() in ents and (multi or head.lower() == plan.source.lower()):
            return FieldRef(ents[head.lower()], rest)
        return FieldRef(plan.source if multi else None, r.path)

    def expr(e: Expr) -> Expr:
        if isinstance(e, FieldRef):
            return ref(e)
        if e.field is None:
            return e
        f = ref(e.field)
        return Agg(e.func, f if isinstance(f, FieldRef) else e.field, e.distinct)

    def cond(c: Cond | None) -> Cond | None:
        if c is None:
            return None
        if isinstance(c, Pred):
            return Pred(expr(c.left), c.op, c.value)
        return BoolOp(c.op, [cond(a) for a in c.args])  # type: ignore[misc]

    out = Plan(plan.entities, [expr(e) for e in plan.select], plan.distinct, cond(plan.where),
               [x if isinstance(x := ref(g), FieldRef) else g for g in plan.group_by],
               cond(plan.having), [OrderItem(expr(o.expr), o.desc) for o in plan.order_by],
               plan.limit, plan.offset)
    if not multi:
        out = _strip_entity(out)
    return out


def _strip_entity(p: Plan) -> Plan:
    def r(x: FieldRef) -> FieldRef:
        return FieldRef(None, x.path)

    def e(x: Expr) -> Expr:
        return r(x) if isinstance(x, FieldRef) else Agg(x.func, r(x.field) if x.field else None, x.distinct)

    def c(x: Cond | None) -> Cond | None:
        if x is None:
            return None
        if isinstance(x, Pred):
            return Pred(e(x.left), x.op, x.value)
        return BoolOp(x.op, [c(a) for a in x.args])  # type: ignore[misc]

    return Plan(p.entities, [e(x) for x in p.select], p.distinct, c(p.where), [r(g) for g in p.group_by],
                c(p.having), [OrderItem(e(o.expr), o.desc) for o in p.order_by], p.limit, p.offset)


def try_parse_plan(text: str) -> Plan | None:
    try:
        return parse_plan(text)
    except PlanSyntaxError:
        return None
