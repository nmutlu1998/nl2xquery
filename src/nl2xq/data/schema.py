"""Target-database schema model.

The schema is where *access structure* lives: whether a logical field is a flat
scalar, an array, a path inside an embedded document, an ES ``nested`` object,
an analysed ``text`` vs ``keyword`` field, or a property reached through a graph
relationship.  The intent plan (IR) never encodes these; customizers and
renderers look them up here.
"""
from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable

# Access-structure kinds (used for template retrieval and structural buckets).
FLAT = "flat"
ARRAY = "array"
NESTED = "nested"
GRAPH = "graph_step"
BUCKET_ORDER = [GRAPH, NESTED, ARRAY, FLAT]  # priority: most complex first


@dataclass
class Field:
    path: str                      # dotted logical path, e.g. "awards.wins"
    dtype: str = "string"          # string | number | bool | date | object
    array: bool = False            # value is (or lies inside) an array
    text: bool = False             # ES analysed text (match semantics)
    keyword: bool = False          # ES keyword (exact semantics)
    keyword_subfield: str | None = None  # e.g. "keyword" for title.keyword
    es_nested: str | None = None   # path of the enclosing ES nested object, if any

    @property
    def is_nested_path(self) -> bool:
        return "." in self.path


@dataclass
class Entity:
    name: str
    fields: dict[str, Field] = field(default_factory=dict)

    def add(self, f: Field) -> None:
        self.fields[f.path] = f


@dataclass
class Relation:
    type: str
    source: str
    target: str
    fields: dict[str, Field] = field(default_factory=dict)


@dataclass
class Schema:
    db_id: str
    entities: dict[str, Entity] = field(default_factory=dict)
    relations: list[Relation] = field(default_factory=list)
    # relational foreign keys (table.col, table.col) -- used for SQL corpora
    foreign_keys: list[tuple[str, str]] = field(default_factory=list)
    # RDF: base IRI of classes/properties (entities = classes, fields = datatype
    # properties, relations = object properties)
    namespace: str = ""

    # ------------------------------------------------------------------ lookup
    def entity(self, name: str) -> Entity | None:
        if name in self.entities:
            return self.entities[name]
        low = name.lower()
        for k, v in self.entities.items():
            if k.lower() == low:
                return v
        return None

    def field(self, entity: str | None, path: str) -> Field | None:
        ents = [self.entity(entity)] if entity else list(self.entities.values())
        for e in ents:
            if e is None:
                continue
            if path in e.fields:
                return e.fields[path]
            low = path.lower()
            for k, f in e.fields.items():
                if k.lower() == low:
                    return f
        return None

    def access_kind(self, entity: str | None, path: str) -> str:
        f = self.field(entity, path)
        if f is None:
            return NESTED if "." in path else FLAT
        if f.es_nested or f.is_nested_path:
            return NESTED
        if f.array:
            return ARRAY
        return FLAT

    def relation_path(self, src: str, dst: str) -> list[Relation] | None:
        """Shortest undirected relation path between two node labels (BFS)."""
        if src == dst:
            return []
        adj: dict[str, list[tuple[str, Relation]]] = {}
        for r in self.relations:
            adj.setdefault(r.source, []).append((r.target, r))
            adj.setdefault(r.target, []).append((r.source, r))
        prev: dict[str, tuple[str, Relation] | None] = {src: None}
        q = deque([src])
        while q:
            cur = q.popleft()
            if cur == dst:
                break
            for nxt, rel in adj.get(cur, []):
                if nxt not in prev:
                    prev[nxt] = (cur, rel)
                    q.append(nxt)
        if dst not in prev:
            return None
        out: list[Relation] = []
        node = dst
        while prev[node] is not None:
            p, rel = prev[node]  # type: ignore[misc]
            out.append(rel)
            node = p
        return list(reversed(out))

    # ----------------------------------------------------------------- render
    def to_prompt(self, with_types: bool = True) -> str:
        """Compact, LLM-friendly schema description that shows access structure."""
        lines = []
        for e in self.entities.values():
            parts = []
            for f in e.fields.values():
                if not with_types:
                    parts.append(f.path)
                    continue
                tags = [f.dtype]
                if f.array:
                    tags.append("array")
                if f.es_nested:
                    tags.append(f"nested:{f.es_nested}")
                if f.text:
                    tags.append("text" + (f"+{f.keyword_subfield}" if f.keyword_subfield else ""))
                elif f.keyword:
                    tags.append("keyword")
                parts.append(f"{f.path} ({', '.join(tags)})")
            lines.append(f"{e.name}: " + "; ".join(parts))
        for r in self.relations:
            props = ", ".join(r.fields) if r.fields else ""
            lines.append(f"(:{r.source})-[:{r.type}{' {' + props + '}' if props else ''}]->(:{r.target})")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "db_id": self.db_id,
            "entities": {
                n: [vars(f) for f in e.fields.values()] for n, e in self.entities.items()
            },
            "relations": [
                {"type": r.type, "source": r.source, "target": r.target,
                 "fields": [vars(f) for f in r.fields.values()]}
                for r in self.relations
            ],
            "foreign_keys": [list(fk) for fk in self.foreign_keys],
            "namespace": self.namespace,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Schema":
        s = cls(d.get("db_id", ""))
        for n, flds in d.get("entities", {}).items():
            e = Entity(n)
            for fd in flds:
                e.add(Field(**fd))
            s.entities[n] = e
        for rd in d.get("relations", []):
            s.relations.append(Relation(rd["type"], rd["source"], rd["target"],
                                        {fd["path"]: Field(**fd) for fd in rd.get("fields", [])}))
        s.foreign_keys = [tuple(x) for x in d.get("foreign_keys", [])]  # type: ignore[misc]
        s.namespace = d.get("namespace", "")
        return s


# ====================================================================== builders
def _dtype(v: Any) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, dict):
        return "object"
    if hasattr(v, "isoformat"):
        return "date"
    return "string"


def infer_from_documents(db_id: str, collections: dict[str, Iterable[dict]]) -> Schema:
    """Infer a document schema (arrays / embedded paths) from sample documents."""
    s = Schema(db_id)
    for coll, docs in collections.items():
        ent = Entity(coll)

        def visit(prefix: str, v: Any, in_array: bool) -> None:
            if isinstance(v, dict):
                for k, sub in v.items():
                    if k == "_id" and not prefix:
                        continue
                    visit(f"{prefix}.{k}" if prefix else k, sub, in_array)
                return
            if isinstance(v, list):
                for item in v[:50]:
                    visit(prefix, item, True)
                if not v and prefix not in ent.fields:
                    ent.add(Field(prefix, "string", array=True))
                return
            f = ent.fields.get(prefix)
            if f is None:
                ent.add(Field(prefix, _dtype(v), array=in_array))
            elif in_array:
                f.array = True

        for d in docs:
            visit("", d, False)
        s.entities[coll] = ent
    return s


def from_es_mapping(db_id: str, mappings: dict[str, dict]) -> Schema:
    """Build a schema from ``{index: mapping}`` (``mapping`` may include the
    top-level ``mappings`` key)."""
    s = Schema(db_id)
    for index, m in mappings.items():
        m = m.get("mappings", m)
        ent = Entity(index)

        def visit(props: dict, prefix: str, nested: str | None) -> None:
            for name, spec in props.items():
                path = f"{prefix}.{name}" if prefix else name
                typ = spec.get("type", "object")
                if "properties" in spec:
                    visit(spec["properties"], path, path if typ == "nested" else nested)
                    continue
                dtype = {"text": "string", "keyword": "string", "date": "date",
                         "boolean": "bool"}.get(typ, "number" if typ in {
                             "integer", "long", "float", "double", "short", "scaled_float"} else "string")
                sub = None
                for sname, sspec in spec.get("fields", {}).items():
                    if sspec.get("type") == "keyword":
                        sub = sname
                ent.add(Field(path, dtype, text=typ == "text", keyword=typ == "keyword",
                              keyword_subfield=sub, es_nested=nested))

        visit(m.get("properties", {}), "", None)
        s.entities[index] = ent
    return s


_NODE_RE = re.compile(r"^\s*-\s*\*\*(?P<label>[^*]+)\*\*\s*$")
# "- `name`: STRING" and "- `name: STRING`" (both occur in Text2Cypher)
_PROP_RE = re.compile(r"^\s*-\s*`(?P<name>[^`:]+?)`?\s*:\s*(?P<type>[A-Z_]+)")
_REL_RE = re.compile(r"\(:\s*`?(?P<src>[\w ]+?)`?\s*(?:\{[^)]*\})?\s*\)-\[:\s*`?(?P<type>[\w ]+?)`?\s*"
                     r"(?:\{[^\]]*\})?\s*\]->\(:\s*`?(?P<dst>[\w ]+?)`?\s*(?:\{[^)]*\})?\s*\)")
_DICT_REL_RE = re.compile(r"\{\s*'start'\s*:\s*`?(?P<src>\w+)`?\s*,\s*'type'\s*:\s*`?(?P<type>\w+)`?\s*,"
                          r"\s*'end'\s*:\s*`?(?P<dst>\w+)`?\s*\}")
_INLINE_NODE_RE = re.compile(r"^\s*(?P<label>\w+)\s*\{(?P<props>[^}]*)\}\s*$")
# ":Label {a: STRING, b: INTEGER}" inside one long line (comma separated)
_INLINE_ANY_RE = re.compile(r"(?:^|[\s,\"]):?(?P<label>\w+)\s*\{(?P<props>[^{}]*)\}")
# "(:Label{label:'Label',id:string,...})" pattern-only format
_PATTERN_NODE_RE = re.compile(r"\(:(?P<label>\w+)\s*\{(?P<props>[^}]*)\}\)")
_TMAP = {"STRING": "string", "INTEGER": "number", "FLOAT": "number", "BOOLEAN": "bool",
         "DATE": "date", "DATE_TIME": "date", "LOCAL_DATE_TIME": "date", "LIST": "string",
         "POINT": "string", "INT": "number", "NUMBER": "number", "DATETIME": "date"}


def _ptype(t: str) -> tuple[str, bool]:
    t = t.strip().strip("'\"").upper()
    if t.startswith("LIST"):
        inner = t[4:].strip("_ <>[]OF")
        return _TMAP.get(inner, "string"), True
    return _TMAP.get(t, "string"), False


def _props(text: str) -> list[Field]:
    out = []
    for p in text.split(","):
        if ":" not in p:
            continue
        n, t = [x.strip().strip("`") for x in p.split(":", 1)]
        if not n or n == "label" or not re.match(r"^\w+$", n):
            continue
        dt, arr = _ptype(t)
        out.append(Field(n, dt, array=arr))
    return out


def _from_apoc_meta(db_id: str, meta: dict) -> Schema:
    """``apoc.meta.schema()`` JSON: {label: {type: node, properties, relationships}}."""
    s = Schema(db_id)
    rel_fields: dict[str, dict[str, Field]] = {}
    for name, d in meta.items():
        if not isinstance(d, dict):
            continue
        props = {}
        for pn, pd in (d.get("properties") or {}).items():
            dt, arr = _ptype(str(pd.get("type", "STRING")) if isinstance(pd, dict) else "STRING")
            props[pn] = Field(pn, dt, array=arr or bool(isinstance(pd, dict) and pd.get("array")))
        if d.get("type") == "relationship":
            rel_fields[name] = props
            continue
        ent = s.entities.setdefault(name, Entity(name))
        ent.fields.update(props)
    seen = set()
    for name, d in meta.items():
        if not isinstance(d, dict) or d.get("type") != "node":
            continue
        for rt, rd in (d.get("relationships") or {}).items():
            for other in rd.get("labels", []):
                src, dst = (name, other) if rd.get("direction") == "out" else (other, name)
                if (src, rt, dst) in seen:
                    continue
                seen.add((src, rt, dst))
                flds = dict(rel_fields.get(rt, {}))
                for pn, pd in (rd.get("properties") or {}).items():
                    dt, arr = _ptype(str(pd.get("type", "STRING")))
                    flds.setdefault(pn, Field(pn, dt, array=arr))
                s.relations.append(Relation(rt, src, dst, flds))
                s.entities.setdefault(other, Entity(other))
    return s


def from_neo4j_text(db_id: str, text: str) -> Schema:
    """Parse the textual schemas used by Neo4j Text2Cypher.

    Handled formats (all occur in the 2024/2025 releases):

    * markdown: ``- **Movie**`` / ``- `title`: STRING`` (or ``- `title: STRING```)
    * compact lines: ``Movie {title: STRING, year: INTEGER}``
    * one-line lists: ``":Entity {name: STRING},:Officer {...}"``
    * relationships ``(:A)-[:REL]->(:B)`` (optionally with ``{...}`` property maps)
      or ``{'start': A, 'type': REL, 'end': B }``
    * ``apoc.meta.schema()`` JSON
    """
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            return _from_apoc_meta(db_id, json.loads(stripped))
        except (ValueError, AttributeError):
            pass
    s = Schema(db_id)
    section = "node"
    cur: Entity | Relation | None = None
    rel_props: dict[str, dict[str, Field]] = {}

    def add_rel(src: str, typ: str, dst: str) -> None:
        if not any(r.type == typ and r.source == src and r.target == dst for r in s.relations):
            s.relations.append(Relation(typ, src, dst))
        for lab in (src, dst):
            s.entities.setdefault(lab, Entity(lab))

    for line in text.splitlines():
        low = line.lower()
        rel_hit = False
        for m in _REL_RE.finditer(line):
            add_rel(m["src"].strip(), m["type"].strip(), m["dst"].strip())
            rel_hit = True
        for m in _DICT_REL_RE.finditer(line):
            add_rel(m["src"], m["type"], m["dst"])
            rel_hit = True
        for m in _PATTERN_NODE_RE.finditer(line):
            ent = s.entities.setdefault(m["label"], Entity(m["label"]))
            for f in _props(m["props"]):
                ent.fields.setdefault(f.path, f)
        if rel_hit and "properties" not in low:
            continue
        # one-line "Node properties are the following: ... Relationship properties ..."
        if "relationship properties" in low and "node properties" in low:
            node_part, _, rel_part = line.partition("elationship properties")
            for part, is_rel in ((node_part, False), (rel_part, True)):
                for m in _INLINE_ANY_RE.finditer(part):
                    if is_rel:
                        rel_props.setdefault(m["label"], {}).update({f.path: f for f in _props(m["props"])})
                    else:
                        ent = s.entities.setdefault(m["label"], Entity(m["label"]))
                        for f in _props(m["props"]):
                            ent.add(f)
            continue
        if "relationship properties" in low:
            section = "relprops"
            if ":" in line and "{" in line:  # same-line list
                for m in _INLINE_ANY_RE.finditer(line.split(":", 1)[1]):
                    rel_props.setdefault(m["label"], {}).update({f.path: f for f in _props(m["props"])})
            continue
        if "node properties" in low or "node labels" in low:
            section = "node"
            if ":" in line and "{" in line:
                for m in _INLINE_ANY_RE.finditer(line.split(":", 1)[1]):
                    ent = s.entities.setdefault(m["label"], Entity(m["label"]))
                    for f in _props(m["props"]):
                        ent.add(f)
            continue
        if "relationships" in low:
            section = "rels"
            continue
        m = _NODE_RE.match(line)
        if m:
            name = m["label"].strip()
            if section == "relprops":
                cur = Relation(name, "", "")
                cur.fields = rel_props.setdefault(name, {})
            else:
                cur = s.entities.setdefault(name, Entity(name))
            continue
        m = _PROP_RE.match(line)
        if m and cur is not None:
            dt, arr = _ptype(m["type"])
            f = Field(m["name"].strip(), dt, array=arr)
            if isinstance(cur, Entity):
                cur.add(f)
            else:
                cur.fields[f.path] = f
            continue
        m = _INLINE_NODE_RE.match(line)
        if m:
            if section == "relprops":
                rel_props.setdefault(m["label"], {}).update({f.path: f for f in _props(m["props"])})
            else:
                ent = s.entities.setdefault(m["label"], Entity(m["label"]))
                for f in _props(m["props"]):
                    ent.add(f)
            continue
        # bare label line (label without properties) in the node section
        if section == "node" and re.fullmatch(r"\s*\w+\s*", line) and not low.strip().endswith(":"):
            s.entities.setdefault(line.strip(), Entity(line.strip()))
    for r in s.relations:
        if r.type in rel_props:
            r.fields = dict(rel_props[r.type])
    return s


def from_spider_tables(entry: dict[str, Any]) -> Schema:
    """Spider ``tables.json`` entry -> relational schema."""
    s = Schema(entry["db_id"])
    tables = entry.get("table_names_original") or entry["table_names"]
    cols = entry.get("column_names_original") or entry["column_names"]
    types = entry.get("column_types", ["text"] * len(cols))
    for t in tables:
        s.entities[t] = Entity(t)
    for (ti, cname), ctype in zip(cols, types):
        if ti < 0:
            continue
        s.entities[tables[ti]].add(Field(cname, "number" if ctype == "number" else
                                         "date" if ctype == "time" else "string"))
    for a, b in entry.get("foreign_keys", []):
        ta, ca = cols[a]
        tb, cb = cols[b]
        s.foreign_keys.append((f"{tables[ta]}.{ca}", f"{tables[tb]}.{cb}"))
    return s


def load_schemas(path: str) -> dict[str, Schema]:
    """Load ``{db_id: schema_dict}`` JSON produced by :meth:`Schema.to_dict`."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return {d["db_id"]: Schema.from_dict(d) for d in raw}
    return {k: Schema.from_dict(v) for k, v in raw.items()}
