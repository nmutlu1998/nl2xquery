"""SQL adapter (source side: Spider / WikiSQL and the SQL-pivot baseline)."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from nl2xq.data.schema import FLAT, Schema
from nl2xq.langs.base import Executor, LanguageAdapter, QueryError, register


_DQ = re.compile(r"'(?:[^']|'')*'|\"((?:[^\"]|\"\")*)\"")


def normalize_quotes(query: str, identifiers: set[str] | None = None) -> str:
    """Spider writes string literals in double quotes; make them single-quoted.
    Double-quoted names listed in ``identifiers`` (e.g. dotted column names of a
    document schema's SQL view) stay identifiers."""
    def rep(m: re.Match) -> str:
        if m.group(0).startswith("'"):
            return m.group(0)
        if identifiers and m.group(1) in identifiers:
            return m.group(0)
        return "'" + m.group(1).replace("'", "''") + "'"
    return _DQ.sub(rep, query)


def parse_sql(query: str, identifiers: set[str] | None = None) -> exp.Expression:
    query = normalize_quotes(query, identifiers)
    try:
        tree = sqlglot.parse_one(query, read="sqlite")
    except sqlglot.errors.ParseError as e:
        raise QueryError(f"sql: {e}") from e
    if tree is None:
        raise QueryError("sql: empty")
    return tree


def sql_skeleton(query: str) -> str:
    tree = parse_sql(query).copy()

    def mask(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Column):
            return exp.column("_c_")
        if isinstance(node, exp.Table):
            return exp.to_table("_t_")
        if isinstance(node, exp.Literal):
            return exp.Literal.string("_v_")
        if isinstance(node, exp.TableAlias):
            return node
        return node

    out = tree.transform(mask).sql(dialect="sqlite")
    return (out.replace("_c_", "<c>").replace("_t_", "<t>").replace("'_v_'", "<v>"))


@register("sql")
class SQLAdapter(LanguageAdapter):
    def parse(self, query: str) -> exp.Expression:
        return parse_sql(query)

    def skeleton(self, query: str) -> str:
        return sql_skeleton(query)

    def structural_kinds(self, query: str, schema: Schema | None = None) -> set[str]:
        return {FLAT}

    def to_ir(self, query, schema=None):
        from nl2xq.langs.sql_ir import sql_to_ir
        return sql_to_ir(query, schema)

    def render(self, plan, schema):
        from nl2xq.langs.sql_ir import render_sql
        return render_sql(plan, schema)


class SQLiteExecutor(Executor):
    """Spider layout: ``<db_dir>/<db_id>/<db_id>.sqlite``."""

    def __init__(self, db_dir: str | Path, max_rows: int = 10000):
        self.db_dir = Path(db_dir)
        self.max_rows = max_rows

    def execute(self, query: str, db_id: str) -> list[dict[str, Any]]:
        path = self.db_dir / db_id / f"{db_id}.sqlite"
        try:
            con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            con.text_factory = lambda b: b.decode(errors="ignore")
            cur = con.execute(query)
            cols = [d[0] for d in cur.description or []]
            rows = [dict(zip(cols, r)) for r in cur.fetchmany(self.max_rows)]
            con.close()
            return rows
        except sqlite3.Error as e:
            raise QueryError(f"sqlite: {e}") from e
