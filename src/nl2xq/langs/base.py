"""Language adapter interface + registry.

Each target language implements parsing, skeleton extraction (for leakage-free
splits and template clustering), query->IR extraction, IR->query rendering and
an executor factory.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:  # pragma: no cover
    from nl2xq.data.schema import Schema
    from nl2xq.ir.plan import Plan


class QueryError(Exception):
    """Query could not be parsed / executed."""


class UnsupportedQuery(QueryError):
    """Query is valid but outside the plan grammar (counts against coverage)."""


class Executor(ABC):
    """Runs a query against database ``db_id`` and returns rows as dicts."""

    @abstractmethod
    def execute(self, query: str, db_id: str) -> list[dict[str, Any]]:
        ...

    def close(self) -> None:  # pragma: no cover - optional
        pass


def _guard(fn, exc_type):
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except QueryError:
            raise
        except RecursionError as e:
            raise exc_type("query too deeply nested") from e
        except Exception as e:  # noqa: BLE001 - malformed model output must never crash evaluation
            raise exc_type(f"{type(e).__name__}: {e}") from e
    return wrapper


class LanguageAdapter(ABC):
    """Subclasses' ``parse``/``skeleton`` raise :class:`QueryError` and
    ``to_ir``/``render`` raise :class:`UnsupportedQuery` for any internal error."""

    name: str = ""

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        for m, et in (("parse", QueryError), ("skeleton", QueryError), ("structural_kinds", QueryError),
                      ("to_ir", UnsupportedQuery), ("render", UnsupportedQuery)):
            if m in cls.__dict__:
                setattr(cls, m, _guard(cls.__dict__[m], et))

    @abstractmethod
    def parse(self, query: str) -> Any:
        """Parse to an internal structure; raise :class:`QueryError` on failure."""

    @abstractmethod
    def skeleton(self, query: str) -> str:
        """Query with schema items and literals masked; keeps operators/structure."""

    def to_ir(self, query: str, schema: "Schema | None" = None) -> "Plan":
        raise UnsupportedQuery(f"{self.name}: to_ir not implemented")

    def render(self, plan: "Plan", schema: "Schema") -> str:
        raise UnsupportedQuery(f"{self.name}: render not implemented")

    def structural_kinds(self, query: str, schema: "Schema | None" = None) -> set[str]:
        """Access-structure kinds touched by the query (flat/array/nested/graph_step)."""
        from nl2xq.data.schema import FLAT
        return {FLAT}

    def is_valid(self, query: str) -> bool:
        try:
            self.parse(query)
            return True
        except QueryError:
            return False


_REGISTRY: dict[str, Callable[[], LanguageAdapter]] = {}


def register(name: str):
    def deco(cls):
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return deco


def get_adapter(name: str) -> LanguageAdapter:
    # import side-effect registration
    from nl2xq.langs import cypher, es, mql, sql  # noqa: F401
    try:
        from nl2xq.langs import sparql  # noqa: F401
    except ImportError:  # pragma: no cover
        pass
    if name not in _REGISTRY:
        raise KeyError(f"unknown language {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()
