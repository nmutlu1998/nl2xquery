"""Cypher adapter: tokenizer, recursive-descent parser (read-only subset),
skeleton extraction and Neo4j executor.

AST conventions (tuples, first element is the node kind):
  expressions: ('lit', v) ('var', n) ('param', n) ('prop', e, key) ('fn', name, distinct, args)
               ('star',) ('bin', op, a, b) ('not', e) ('neg', e) ('list', [..]) ('map', {..})
               ('isnull', e, negated) ('idx', e, i) ('slice', e, a, b) ('case', ...)
               ('pattern', Path) ('listcomp', ...) ('exists_sub', [clauses])
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from nl2xq.data.schema import FLAT, GRAPH, Schema
from nl2xq.langs.base import Executor, LanguageAdapter, QueryError, register

KEYWORDS = {
    "MATCH", "OPTIONAL", "WHERE", "RETURN", "WITH", "ORDER", "BY", "ASC", "ASCENDING", "DESC",
    "DESCENDING", "SKIP", "LIMIT", "AND", "OR", "XOR", "NOT", "IN", "STARTS", "ENDS", "CONTAINS",
    "IS", "NULL", "TRUE", "FALSE", "DISTINCT", "AS", "UNWIND", "CASE", "WHEN", "THEN", "ELSE",
    "END", "UNION", "ALL", "CALL", "YIELD", "CREATE", "MERGE", "SET", "DELETE", "DETACH",
    "REMOVE", "FOREACH", "LOAD", "CSV", "EXISTS", "COUNT", "ON",
}
CLAUSE_START = {"MATCH", "OPTIONAL", "WITH", "RETURN", "UNWIND", "CALL", "UNION", "CREATE",
                "MERGE", "SET", "DELETE", "DETACH", "REMOVE", "FOREACH", "LOAD"}

_TOKEN_RE = re.compile(r"""
  (?P<ws>\s+|//[^\n]*|/\*.*?\*/)
| (?P<str>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")
| (?P<bt>`[^`]*`)
| (?P<num>\d+\.\d+(?:[eE][+-]?\d+)?|\d+(?:[eE][+-]?\d+)?|\.\d+)
| (?P<param>\$\w+)
| (?P<id>[A-Za-z_][A-Za-z0-9_]*)
| (?P<op><>|<=|>=|=~|->|<-|\.\.|\+=|!=|[()\[\]{}:,.|*=<>+\-/%^;])
""", re.S | re.X)


@dataclass
class Tok:
    kind: str   # str num id bt param op eof
    val: str
    pos: int

    @property
    def up(self) -> str:
        return self.val.upper() if self.kind == "id" else self.val


def tokenize(q: str) -> list[Tok]:
    out, i = [], 0
    while i < len(q):
        m = _TOKEN_RE.match(q, i)
        if not m:
            raise QueryError(f"cypher: bad character {q[i]!r} at {i}")
        kind = m.lastgroup
        if kind != "ws":
            out.append(Tok(kind, m.group(), i))
        i = m.end()
    out.append(Tok("eof", "", len(q)))
    return out


def _unquote(s: str) -> str:
    body = s[1:-1]
    return re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t"}.get(m.group(1), m.group(1)), body)


@dataclass
class NodePat:
    var: str | None = None
    labels: list[str] = field(default_factory=list)
    props: dict[str, Any] = field(default_factory=dict)


@dataclass
class RelPat:
    var: str | None = None
    types: list[str] = field(default_factory=list)
    props: dict[str, Any] = field(default_factory=dict)
    direction: str = "-"          # '->', '<-', '-'
    varlen: tuple[int | None, int | None] | None = None


@dataclass
class Path:
    elements: list[Any]           # NodePat, RelPat, NodePat, ...
    var: str | None = None
    func: str | None = None       # shortestPath / allShortestPaths

    @property
    def nodes(self) -> list[NodePat]:
        return self.elements[0::2]

    @property
    def rels(self) -> list[RelPat]:
        return self.elements[1::2]


@dataclass
class Match:
    patterns: list[Path]
    optional: bool = False
    where: Any = None


@dataclass
class Projection:          # WITH / RETURN
    kind: str              # 'with' | 'return'
    items: list[tuple[Any, str | None]]
    distinct: bool = False
    order: list[tuple[Any, bool]] = field(default_factory=list)  # (expr, desc)
    skip: Any = None
    limit: Any = None
    where: Any = None      # WITH ... WHERE
    star: bool = False


@dataclass
class Unwind:
    expr: Any
    alias: str


@dataclass
class RawClause:
    name: str
    tokens: list[Tok]


class Parser:
    def __init__(self, q: str):
        self.toks = tokenize(q)
        self.i = 0

    # -------------------------------------------------------------- helpers
    @property
    def t(self) -> Tok:
        return self.toks[self.i]

    def la(self, k: int = 1) -> Tok:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def is_kw(self, *kws: str) -> bool:
        return self.t.kind == "id" and self.t.up in kws

    def eat_kw(self, kw: str) -> bool:
        if self.is_kw(kw):
            self.i += 1
            return True
        return False

    def is_op(self, op: str) -> bool:
        return self.t.kind == "op" and self.t.val == op

    def eat_op(self, op: str) -> bool:
        if self.is_op(op):
            self.i += 1
            return True
        return False

    def expect_op(self, op: str) -> None:
        if not self.eat_op(op):
            raise QueryError(f"cypher: expected {op!r} at {self.t.pos} got {self.t.val!r}")

    def expect_kw(self, kw: str) -> None:
        if not self.eat_kw(kw):
            raise QueryError(f"cypher: expected {kw} at {self.t.pos} got {self.t.val!r}")

    def name(self) -> str:
        t = self.t
        if t.kind == "id":
            self.i += 1
            return t.val
        if t.kind == "bt":
            self.i += 1
            return t.val[1:-1]
        raise QueryError(f"cypher: expected name at {t.pos} got {t.val!r}")

    # -------------------------------------------------------------- clauses
    def query(self) -> list[Any]:
        clauses: list[Any] = []
        while self.t.kind != "eof":
            if self.eat_op(";"):
                continue
            clauses.append(self.clause())
        if not clauses:
            raise QueryError("cypher: empty query")
        return clauses

    def clause(self) -> Any:
        if self.is_kw("OPTIONAL"):
            self.i += 1
            self.expect_kw("MATCH")
            return self.match(True)
        if self.eat_kw("MATCH"):
            return self.match(False)
        if self.eat_kw("WITH"):
            return self.projection("with")
        if self.eat_kw("RETURN"):
            return self.projection("return")
        if self.eat_kw("UNWIND"):
            e = self.expr()
            self.expect_kw("AS")
            return Unwind(e, self.name())
        if self.t.kind == "id" and self.t.up in CLAUSE_START:
            return self.raw()
        raise QueryError(f"cypher: unexpected {self.t.val!r} at {self.t.pos}")

    def raw(self) -> RawClause:
        name = self.t.up
        start = self.i
        self.i += 1
        depth = 0
        while self.t.kind != "eof":
            if self.t.kind == "op" and self.t.val in "([{":
                depth += 1
            elif self.t.kind == "op" and self.t.val in ")]}":
                depth -= 1
            elif depth == 0 and self.t.kind == "id" and self.t.up in CLAUSE_START - {"SET"} \
                    and not (name == "UNION" and self.t.up == "ALL"):
                break
            self.i += 1
        return RawClause(name, self.toks[start:self.i])

    def match(self, optional: bool) -> Match:
        pats = [self.path()]
        while self.eat_op(","):
            pats.append(self.path())
        where = self.expr() if self.eat_kw("WHERE") else None
        return Match(pats, optional, where)

    def projection(self, kind: str) -> Projection:
        p = Projection(kind, [])
        p.distinct = self.eat_kw("DISTINCT")
        if self.eat_op("*"):
            p.star = True
            if not self.eat_op(","):
                pass
        if not (p.star and not self._starts_item()):
            while True:
                e = self.expr()
                alias = self.name() if self.eat_kw("AS") else None
                p.items.append((e, alias))
                if not self.eat_op(","):
                    break
        if self.is_kw("ORDER"):
            self.i += 1
            self.expect_kw("BY")
            while True:
                e = self.expr()
                desc = False
                if self.is_kw("DESC", "DESCENDING"):
                    desc = True
                    self.i += 1
                elif self.is_kw("ASC", "ASCENDING"):
                    self.i += 1
                p.order.append((e, desc))
                if not self.eat_op(","):
                    break
        if self.eat_kw("SKIP"):
            p.skip = self.expr()
        if self.eat_kw("LIMIT"):
            p.limit = self.expr()
        if kind == "with" and self.eat_kw("WHERE"):
            p.where = self.expr()
        return p

    def _starts_item(self) -> bool:
        return not (self.t.kind == "eof" or (self.t.kind == "id" and self.t.up in CLAUSE_START | {
            "ORDER", "SKIP", "LIMIT", "WHERE"}) or self.is_op(";"))

    # ------------------------------------------------------------- patterns
    def path(self) -> Path:
        var = None
        if self.t.kind in ("id", "bt") and self.la().kind == "op" and self.la().val == "=":
            var = self.name()
            self.i += 1
        func = None
        if self.t.kind == "id" and self.t.val.lower() in ("shortestpath", "allshortestpaths") \
                and self.la().val == "(":
            func = self.t.val
            self.i += 2
        elems = [self.node()]
        while self.is_op("-") or self.is_op("<-") or self.is_op("->") or self.is_op("<"):
            rel = self.rel()
            elems += [rel, self.node()]
        if func:
            self.expect_op(")")
        return Path(elems, var, func)

    def node(self) -> NodePat:
        self.expect_op("(")
        n = NodePat()
        if self.t.kind in ("id", "bt"):
            n.var = self.name()
        while self.eat_op(":"):
            n.labels.append(self.name())
            while self.eat_op("|") or self.eat_op("&"):
                n.labels.append(self.name())
        if self.is_op("{"):
            n.props = self.map_lit()
        elif self.t.kind == "param":
            n.props = {"$param": ("param", self.t.val[1:])}
            self.i += 1
        if self.eat_kw("WHERE"):
            n.props["$where"] = self.expr()
        self.expect_op(")")
        return n

    def rel(self) -> RelPat:
        r = RelPat()
        left = False
        if self.eat_op("<-"):
            left = True
        elif self.eat_op("<"):
            self.expect_op("-")
            left = True
        else:
            self.expect_op("-")
        if self.eat_op("["):
            if self.t.kind in ("id", "bt"):
                r.var = self.name()
            if self.eat_op(":"):
                r.types.append(self.name())
                while self.eat_op("|"):
                    self.eat_op(":")
                    r.types.append(self.name())
            if self.eat_op("*"):
                lo = hi = None
                if self.t.kind == "num":
                    lo = int(self.t.val)
                    hi = lo
                    self.i += 1
                if self.eat_op(".."):
                    hi = None
                    if self.t.kind == "num":
                        hi = int(self.t.val)
                        self.i += 1
                elif self.t.kind == "num":
                    pass
                r.varlen = (lo, hi)
            if self.is_op("{"):
                r.props = self.map_lit()
            if self.eat_kw("WHERE"):
                r.props["$where"] = self.expr()
            self.expect_op("]")
        if self.eat_op("->"):
            r.direction = "->"
        elif self.eat_op("-"):
            r.direction = "<-" if left else "-"
        elif self.is_op(">"):
            self.i += 1
            r.direction = "->"
        else:
            raise QueryError(f"cypher: bad relationship at {self.t.pos}")
        if left and r.direction == "->":
            raise QueryError("cypher: bidirectional arrow")
        return r

    def map_lit(self) -> dict[str, Any]:
        self.expect_op("{")
        out: dict[str, Any] = {}
        while not self.is_op("}"):
            k = self.name() if self.t.kind != "str" else _unquote(self._adv().val)
            self.expect_op(":")
            out[k] = self.expr()
            if not self.eat_op(","):
                break
        self.expect_op("}")
        return out

    def _adv(self) -> Tok:
        t = self.t
        self.i += 1
        return t

    # ---------------------------------------------------------- expressions
    def expr(self) -> Any:
        return self.or_()

    def or_(self) -> Any:
        a = self.xor_()
        while self.eat_kw("OR"):
            a = ("bin", "OR", a, self.xor_())
        return a

    def xor_(self) -> Any:
        a = self.and_()
        while self.eat_kw("XOR"):
            a = ("bin", "XOR", a, self.and_())
        return a

    def and_(self) -> Any:
        a = self.not_()
        while self.eat_kw("AND"):
            a = ("bin", "AND", a, self.not_())
        return a

    def not_(self) -> Any:
        if self.eat_kw("NOT"):
            return ("not", self.not_())
        return self.cmp()

    def cmp(self) -> Any:
        a = self.add()
        while True:
            t = self.t
            if t.kind == "op" and t.val in ("=", "<>", "!=", "<", ">", "<=", ">=", "=~"):
                self.i += 1
                a = ("bin", "<>" if t.val == "!=" else t.val, a, self.add())
            elif self.is_kw("IN"):
                self.i += 1
                a = ("bin", "IN", a, self.add())
            elif self.is_kw("STARTS") or self.is_kw("ENDS"):
                op = self.t.up + " WITH"
                self.i += 1
                self.expect_kw("WITH")
                a = ("bin", op, a, self.add())
            elif self.is_kw("CONTAINS"):
                self.i += 1
                a = ("bin", "CONTAINS", a, self.add())
            elif self.is_kw("IS"):
                self.i += 1
                neg = self.eat_kw("NOT")
                self.expect_kw("NULL")
                a = ("isnull", a, neg)
            else:
                return a

    def add(self) -> Any:
        a = self.mul()
        while self.t.kind == "op" and self.t.val in ("+", "-"):
            op = self._adv().val
            a = ("bin", op, a, self.mul())
        return a

    def mul(self) -> Any:
        a = self.pow_()
        while self.t.kind == "op" and self.t.val in ("*", "/", "%"):
            op = self._adv().val
            a = ("bin", op, a, self.pow_())
        return a

    def pow_(self) -> Any:
        a = self.unary()
        if self.eat_op("^"):
            a = ("bin", "^", a, self.pow_())
        return a

    def unary(self) -> Any:
        if self.eat_op("-"):
            e = self.unary()
            return ("lit", -e[1]) if e[0] == "lit" and isinstance(e[1], (int, float)) else ("neg", e)
        if self.eat_op("+"):
            return self.unary()
        return self.postfix(self.atom())

    def postfix(self, e: Any) -> Any:
        while True:
            if self.is_op(".") and self.la().kind in ("id", "bt"):
                self.i += 1
                e = ("prop", e, self.name())
            elif self.is_op("["):
                self.i += 1
                a = None if self.is_op("..") else self.expr()
                if self.eat_op(".."):
                    b = None if self.is_op("]") else self.expr()
                    self.expect_op("]")
                    e = ("slice", e, a, b)
                else:
                    self.expect_op("]")
                    e = ("idx", e, a)
            elif self.is_op(":") and e[0] == "var":   # label predicate  n:Label
                labels = []
                while self.eat_op(":"):
                    labels.append(self.name())
                e = ("haslabel", e, labels)
            else:
                return e

    def atom(self) -> Any:
        t = self.t
        if t.kind == "str":
            self.i += 1
            return ("lit", _unquote(t.val))
        if t.kind == "num":
            self.i += 1
            return ("lit", float(t.val) if any(c in t.val for c in ".eE") else int(t.val))
        if t.kind == "param":
            self.i += 1
            return ("param", t.val[1:])
        if t.kind == "op" and t.val == "[":
            return self.list_or_comp()
        if t.kind == "op" and t.val == "{":
            return ("map", self.map_lit())
        if t.kind == "op" and t.val == "(":
            save = self.i
            try:
                p = self.path()
                if p.rels:
                    return ("pattern", p)
            except QueryError:
                pass
            self.i = save + 1
            e = self.expr()
            self.expect_op(")")
            return e
        if t.kind == "op" and t.val == "*":
            self.i += 1
            return ("star",)
        if t.kind == "id":
            up = t.up
            if up == "TRUE" or up == "FALSE":
                self.i += 1
                return ("lit", up == "TRUE")
            if up == "NULL":
                self.i += 1
                return ("lit", None)
            if up == "CASE":
                return self.case()
            if up in ("EXISTS", "COUNT") and self.la().val == "{":
                self.i += 2
                sub = Parser.__new__(Parser)
                # parse subquery tokens until matching }
                depth, j = 1, self.i
                while depth:
                    if self.toks[j].kind == "eof":
                        raise QueryError("cypher: unterminated subquery")
                    if self.toks[j].val == "{":
                        depth += 1
                    elif self.toks[j].val == "}":
                        depth -= 1
                    j += 1
                sub.toks = self.toks[self.i:j - 1] + [Tok("eof", "", 0)]
                sub.i = 0
                if sub.t.val == "(":
                    clauses: list[Any] = [sub.match(False)]
                else:
                    clauses = sub.query()
                self.i = j
                return ("exists_sub" if up == "EXISTS" else "count_sub", clauses)
            if self.la().kind == "op" and self.la().val == "(":
                name = t.val
                self.i += 2
                distinct = self.eat_kw("DISTINCT")
                args = []
                while not self.is_op(")"):
                    args.append(self.expr())
                    if not self.eat_op(","):
                        break
                self.expect_op(")")
                return ("fn", name.lower() if name.upper() in _CASE_FREE_FUNCS else name, distinct, args)
            if up in KEYWORDS - {"COUNT", "EXISTS", "ALL"}:
                raise QueryError(f"cypher: unexpected keyword {t.val} at {t.pos}")
            self.i += 1
            return ("var", t.val)
        if t.kind == "bt":
            self.i += 1
            return ("var", t.val[1:-1])
        raise QueryError(f"cypher: unexpected {t.val!r} at {t.pos}")

    def list_or_comp(self) -> Any:
        self.expect_op("[")
        # list comprehension: [x IN list WHERE pred | expr]
        if self.t.kind == "id" and self.la().kind == "id" and self.la().up == "IN":
            var = self.name()
            self.i += 1
            src = self.expr()
            pred = self.expr() if self.eat_kw("WHERE") else None
            proj = self.expr() if self.eat_op("|") else None
            self.expect_op("]")
            return ("listcomp", var, src, pred, proj)
        if self.t.val == "(":  # pattern comprehension
            save = self.i
            try:
                p = self.path()
                pred = self.expr() if self.eat_kw("WHERE") else None
                self.expect_op("|")
                proj = self.expr()
                self.expect_op("]")
                return ("patcomp", p, pred, proj)
            except QueryError:
                self.i = save
        items = []
        while not self.is_op("]"):
            items.append(self.expr())
            if not self.eat_op(","):
                break
        self.expect_op("]")
        return ("list", items)

    def case(self) -> Any:
        self.expect_kw("CASE")
        subject = None if self.is_kw("WHEN") else self.expr()
        whens = []
        while self.eat_kw("WHEN"):
            c = self.expr()
            self.expect_kw("THEN")
            whens.append((c, self.expr()))
        default = self.expr() if self.eat_kw("ELSE") else None
        self.expect_kw("END")
        return ("case", subject, whens, default)


_CASE_FREE_FUNCS = {"COUNT", "SUM", "AVG", "MIN", "MAX", "COLLECT", "TOLOWER", "TOUPPER", "SIZE",
                    "TOINTEGER", "TOFLOAT", "TOSTRING", "ID", "LABELS", "TYPE", "EXISTS", "DATE",
                    "DURATION", "ROUND", "ABS", "COALESCE", "KEYS", "NODES", "RELATIONSHIPS",
                    "LENGTH", "HEAD", "LAST", "TRIM", "SPLIT", "SUBSTRING", "ELEMENTID",
                    "PERCENTILECONT", "PERCENTILEDISC", "STDEV", "DATETIME", "ANY", "ALL", "NONE",
                    "SINGLE", "REDUCE", "RANGE", "REVERSE", "REPLACE", "TOBOOLEAN"}


def parse_cypher(q: str) -> list[Any]:
    return Parser(q).query()


# ----------------------------------------------------------------- skeleton
def cypher_skeleton(q: str) -> str:
    toks = tokenize(q)
    out: list[str] = []
    varmap: dict[str, str] = {}
    stack: list[str] = []          # open brackets
    prev_kw = ""
    for i, t in enumerate(toks):
        if t.kind == "eof":
            break
        prev = toks[i - 1] if i else None
        nxt = toks[i + 1]
        if t.kind == "op":
            if t.val in "([{":
                stack.append(t.val)
            elif t.val in ")]}" and stack:
                stack.pop()
            out.append(t.val)
            continue
        if t.kind in ("str", "num"):
            out.append("<n>" if prev_kw in ("LIMIT", "SKIP") and t.kind == "num" else "<v>")
            prev_kw = ""
            continue
        if t.kind == "param":
            out.append("<v>")
            continue
        name = t.val[1:-1] if t.kind == "bt" else t.val
        if prev is not None and prev.kind == "op" and prev.val == "." :
            out.append("<p>")
        elif prev is not None and prev.kind == "op" and prev.val in (":", "|") and \
                (not stack or stack[-1] != "{"):
            out.append("<L>")
        elif stack and stack[-1] == "{" and nxt.kind == "op" and nxt.val == ":":
            out.append("<p>")
        elif t.kind == "id" and (t.up in KEYWORDS or (nxt.kind == "op" and nxt.val == "(")):
            out.append(t.up if t.up in KEYWORDS else t.val.lower())
            prev_kw = t.up
            continue
        else:
            if name not in varmap:
                varmap[name] = f"v{len(varmap) + 1}"
            out.append(varmap[name])
        prev_kw = ""
    s = " ".join(out)
    s = re.sub(r"\s*([().\[\]{}:,|])\s*", r"\1", s)
    s = re.sub(r"\s*(->|<-|-)\s*", r"\1", s)
    return s


# ----------------------------------------------------------- AST utilities
def walk_expr(e: Any):
    if isinstance(e, tuple):
        yield e
        for x in e[1:]:
            yield from walk_expr(x)
    elif isinstance(e, list):
        for x in e:
            yield from walk_expr(x)
    elif isinstance(e, dict):
        for x in e.values():
            yield from walk_expr(x)
    elif isinstance(e, (Path,)):
        for el in e.elements:
            yield from walk_expr(el.props)


@register("cypher")
class CypherAdapter(LanguageAdapter):
    def parse(self, query: str) -> list[Any]:
        return parse_cypher(query)

    def skeleton(self, query: str) -> str:
        return cypher_skeleton(query)

    def structural_kinds(self, query: str, schema: Schema | None = None) -> set[str]:
        clauses = parse_cypher(query)
        kinds: set[str] = set()
        for c in clauses:
            if isinstance(c, Match):
                if any(p.rels for p in c.patterns) or len(c.patterns) > 1:
                    kinds.add(GRAPH)
                if any(e[0] == "pattern" for e in walk_expr(c.where)):
                    kinds.add(GRAPH)
            if isinstance(c, (Match, Projection)):
                exprs = [c.where] + ([i for i, _ in c.items] if isinstance(c, Projection) else [])
                if any(e[0] in ("pattern", "patcomp", "exists_sub", "count_sub") for e in walk_expr(exprs)):
                    kinds.add(GRAPH)
        return kinds or {FLAT}

    def to_ir(self, query, schema=None):
        from nl2xq.langs.cypher_ir import cypher_to_ir
        return cypher_to_ir(parse_cypher(query), schema)

    def render(self, plan, schema):
        from nl2xq.langs.cypher_ir import render_cypher
        return render_cypher(plan, schema)


class Neo4jExecutor(Executor):
    """Executes Cypher through the official ``neo4j`` driver.

    ``db_map`` maps ``db_id`` -> (uri, user, password, database) for setups like
    the Neo4j demo servers used by Text2Cypher. With ``demo_aliases`` every
    other ``db_id`` is taken to be a demo-server alias whose user, password and
    database are all the alias (the convention of demo.neo4jlabs.com).
    """

    def __init__(self, uri: str | None = None, auth: tuple[str, str] | None = None,
                 db_map: dict[str, tuple] | None = None, timeout: float = 30.0, max_rows: int = 10000,
                 demo_aliases: bool = False):
        try:
            import neo4j  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install neo4j") from e
        self.uri, self.auth, self.db_map = uri, auth, db_map or {}
        self.timeout, self.max_rows, self.demo_aliases = timeout, max_rows, demo_aliases
        self._drivers: dict[Any, Any] = {}

    def _driver(self, uri: str, auth: Any):
        import neo4j
        key = (uri, tuple(auth) if auth else None)   # demo dbs share a uri, not credentials
        if key not in self._drivers:
            self._drivers[key] = neo4j.GraphDatabase.driver(uri, auth=auth)
        return self._drivers[key]

    def execute(self, query: str, db_id: str) -> list[dict[str, Any]]:
        import neo4j
        if db_id in self.db_map:
            uri, user, pwd, database = self.db_map[db_id]
            auth = (user, pwd)
        elif self.demo_aliases:
            if not db_id or db_id.startswith("schema-"):
                raise QueryError(f"cypher: no database alias for {db_id!r} "
                                 "(load with --alias-source to recover it)")
            # releases name them "neo4jlabs_demo_db_movies"; the server knows "movies"
            name = db_id.removeprefix("neo4jlabs_demo_db_")
            uri, auth, database = self.uri, (name, name), name
        else:
            uri, auth, database = self.uri, self.auth, db_id or None
        try:
            with self._driver(uri, auth).session(database=database,
                                                 default_access_mode=neo4j.READ_ACCESS) as s:
                res = s.run(neo4j.Query(query, timeout=self.timeout))
                rows = []
                for rec in res:
                    rows.append({k: _plain(v) for k, v in rec.items()})
                    if len(rows) >= self.max_rows:
                        break
                return rows
        except Exception as e:
            raise QueryError(f"neo4j execution failed: {e}") from e

    def close(self) -> None:
        for d in self._drivers.values():
            d.close()


def _plain(v: Any) -> Any:
    if hasattr(v, "items") and hasattr(v, "labels"):      # Node
        return dict(v.items())
    if hasattr(v, "items") and hasattr(v, "type"):        # Relationship
        return dict(v.items())
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if hasattr(v, "iso_format"):
        return v.iso_format()
    return v
