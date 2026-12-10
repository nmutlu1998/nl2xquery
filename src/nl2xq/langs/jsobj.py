"""Relaxed JavaScript-literal parser for mongo-shell queries.

Handles unquoted / ``$``-prefixed keys, single quotes, trailing commas, regex
literals, ``ISODate(..)``, ``new Date(..)``, ``ObjectId(..)``, ``NumberInt(..)`` etc.
"""
from __future__ import annotations

import datetime as _dt
import re
from typing import Any

from nl2xq.langs.base import QueryError


class ObjectId(str):
    """Marker type for ObjectId literals (kept as hex string)."""


_IDENT_START = re.compile(r"[A-Za-z_$]")
_IDENT = re.compile(r"[A-Za-z0-9_$.]*")
_NUM = re.compile(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_REGEX_FLAGS = {"i": re.I, "m": re.M, "s": re.S, "x": re.X}


def parse_date(s: str) -> _dt.datetime:
    s = s.strip().replace("Z", "+00:00")
    try:
        d = _dt.datetime.fromisoformat(s)
    except ValueError as e:
        raise QueryError(f"bad date {s!r}") from e
    return d.replace(tzinfo=None) if d.tzinfo else d


class JSParser:
    def __init__(self, text: str, pos: int = 0):
        self.s = text
        self.i = pos

    # --------------------------------------------------------------- helpers
    def ws(self) -> None:
        s, n = self.s, len(self.s)
        while self.i < n:
            c = s[self.i]
            if c.isspace():
                self.i += 1
            elif s.startswith("//", self.i):
                j = s.find("\n", self.i)
                self.i = n if j < 0 else j
            elif s.startswith("/*", self.i):
                j = s.find("*/", self.i)
                self.i = n if j < 0 else j + 2
            else:
                break

    def peek(self) -> str:
        self.ws()
        return self.s[self.i] if self.i < len(self.s) else ""

    def expect(self, ch: str) -> None:
        if self.peek() != ch:
            raise QueryError(f"expected {ch!r} at {self.i}: {self.s[self.i:self.i + 20]!r}")
        self.i += 1

    def eof(self) -> bool:
        return self.peek() == ""

    # ---------------------------------------------------------------- values
    def value(self) -> Any:
        c = self.peek()
        if c == "{":
            return self.obj()
        if c == "[":
            return self.arr()
        if c and c in "\"'":
            return self.string()
        if c == "/":
            return self.regex()
        if c == "-" or c == "." or c.isdigit():
            m = _NUM.match(self.s, self.i)
            if not m:
                raise QueryError(f"bad number at {self.i}")
            self.i = m.end()
            t = m.group()
            return float(t) if any(x in t for x in ".eE") else int(t)
        if c and _IDENT_START.match(c):
            return self.ident_value()
        raise QueryError(f"unexpected {c!r} at {self.i}")

    def string(self) -> str:
        q = self.s[self.i]
        self.i += 1
        out = []
        while self.i < len(self.s):
            c = self.s[self.i]
            if c == "\\":
                nxt = self.s[self.i + 1: self.i + 2]
                out.append({"n": "\n", "t": "\t", "r": "\r"}.get(nxt, nxt))
                self.i += 2
                continue
            if c == q:
                self.i += 1
                return "".join(out)
            out.append(c)
            self.i += 1
        raise QueryError("unterminated string")

    def regex(self) -> re.Pattern:
        self.i += 1
        out = []
        while self.i < len(self.s):
            c = self.s[self.i]
            if c == "\\":
                out.append(self.s[self.i: self.i + 2])
                self.i += 2
                continue
            if c == "/":
                self.i += 1
                break
            out.append(c)
            self.i += 1
        else:
            raise QueryError("unterminated regex")
        flags = 0
        while self.i < len(self.s) and self.s[self.i].isalpha():
            flags |= _REGEX_FLAGS.get(self.s[self.i], 0)
            self.i += 1
        try:
            return re.compile("".join(out), flags)
        except re.error as e:
            raise QueryError(f"bad regex: {e}") from e

    def ident(self) -> str:
        self.ws()
        m = _IDENT.match(self.s, self.i)
        assert m
        self.i = m.end()
        return m.group()

    def call_args(self) -> list[Any]:
        self.expect("(")
        args = []
        while self.peek() != ")":
            args.append(self.value())
            if self.peek() == ",":
                self.i += 1
        self.expect(")")
        return args

    def ident_value(self) -> Any:
        name = self.ident()
        if name == "new":
            name = self.ident()
        if name in ("true", "false"):
            return name == "true"
        if name in ("null", "undefined"):
            return None
        if self.peek() == "(":
            args = self.call_args()
            if name in ("ISODate", "Date", "ISODate.parse"):
                return parse_date(args[0]) if args else _dt.datetime(2000, 1, 1)
            if name == "ObjectId":
                return ObjectId(args[0] if args else "")
            if name in ("NumberInt", "NumberLong", "NumberDecimal", "Number"):
                return float(args[0]) if "." in str(args[0]) else int(args[0])
            if name == "RegExp":
                flags = 0
                for ch in (args[1] if len(args) > 1 else ""):
                    flags |= _REGEX_FLAGS.get(ch, 0)
                return re.compile(args[0], flags)
            raise QueryError(f"unknown constructor {name}")
        raise QueryError(f"bare identifier {name!r} not supported")

    def key(self) -> str:
        c = self.peek()
        if c and c in "\"'":
            return self.string()
        if c.isdigit():
            return str(self.value())
        k = self.ident()
        if not k:
            raise QueryError(f"bad key at {self.i}")
        return k

    def obj(self) -> dict:
        self.expect("{")
        out: dict[str, Any] = {}
        while self.peek() != "}":
            k = self.key()
            self.expect(":")
            out[k] = self.value()
            if self.peek() == ",":
                self.i += 1
            elif self.peek() != "}":
                raise QueryError(f"expected , or }} at {self.i}")
        self.i += 1
        return out

    def arr(self) -> list:
        self.expect("[")
        out = []
        while self.peek() != "]":
            out.append(self.value())
            if self.peek() == ",":
                self.i += 1
            elif self.peek() != "]":
                raise QueryError(f"expected , or ] at {self.i}")
        self.i += 1
        return out


def loads(text: str) -> Any:
    p = JSParser(text)
    v = p.value()
    if not p.eof():
        raise QueryError(f"trailing text at {p.i}")
    return v


def dumps(v: Any) -> str:
    """Mongo-shell style serialisation (inverse of :func:`loads`)."""
    import json
    if isinstance(v, dict):
        return "{" + ", ".join(f"{json.dumps(k)}: {dumps(x)}" for k, x in v.items()) + "}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(dumps(x) for x in v) + "]"
    if isinstance(v, re.Pattern):
        fl = "".join(ch for ch, f in _REGEX_FLAGS.items() if v.flags & f)
        return f"/{v.pattern}/{fl}"
    if isinstance(v, ObjectId):
        return f'ObjectId("{v}")'
    if isinstance(v, _dt.datetime):
        return f'ISODate("{v.isoformat()}")'
    if isinstance(v, bool) or v is None:
        return json.dumps(v)
    return json.dumps(v, ensure_ascii=False)
