"""Pure comparison of authored values or already-resolved configuration snapshots.

No defaults, aliases, environment, source files or resolver are consulted. A
historical resolved Run is compared as saved, even when today's rules differ.
These records describe differences; they are not executable JSON Patch steps.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math


MAX_DEPTH = 32
MAX_NODES = 50000
MAX_DOCUMENT_BYTES = 2 * 1024 * 1024
MAX_DIFF_BYTES = 8 * 1024 * 1024
_MISSING = object()


def _document(value, label):
    """Bound the transport workload without imposing training parameter rules."""
    if type(value) is not dict:
        raise ValueError(label + " must be a JSON object")
    count = 0

    def visit(item, depth):
        nonlocal count
        count += 1
        if depth > MAX_DEPTH or count > MAX_NODES:
            raise ValueError(label + " exceeds the JSON structural limit")
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float and math.isfinite(item):
            return
        if type(item) is list:
            for child in item:
                visit(child, depth + 1)
            return
        if type(item) is dict and all(type(key) is str for key in item):
            for child in item.values():
                visit(child, depth + 1)
            return
        raise ValueError(label + " must contain finite JSON values and string keys")

    visit(value, 0)
    if len(_encoded(value)) > MAX_DOCUMENT_BYTES:
        raise ValueError(label + " exceeds the JSON byte limit")
    return value


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _escape(key):
    return key.replace("~", "~0").replace("/", "~1")


def _pointer_parts(path):
    if path == "":
        return []
    if not path.startswith("/"):
        raise ValueError("Provenance keys must be JSON Pointers")
    parts = []
    for encoded in path[1:].split("/"):
        decoded = encoded.replace("~1", "/").replace("~0", "~")
        if _escape(decoded) != encoded:
            raise ValueError("Provenance keys must use valid JSON Pointer escaping")
        parts.append(decoded)
    return parts


def _provenance(value, label):
    value = {} if value is None else _document(value, label)
    result = _SourceIndex(value)
    for path in value:
        if len(_pointer_parts(path)) > MAX_DEPTH:
            raise ValueError("Provenance pointer exceeds the JSON structural limit")
        # Index ancestors once. Scanning every provenance key for each field
        # would make a wide but bounded configuration quadratic to compare.
        ancestor = ""
        for encoded in path[1:].split("/") if path else ():
            result.descendants.setdefault(ancestor, {})[path] = value[path]
            ancestor += "/" + encoded
    return result


class _SourceIndex(dict):
    def __init__(self, value):
        super().__init__(value)
        self.descendants = {}


def _same(left, right):
    # Python normally treats False == 0 and 1 == 1.0. Configuration inspection
    # must preserve those authored representations instead of normalizing them.
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_same(value, right[key]) for key, value in left.items())
    if type(left) is list:
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    if type(left) is float and left == right == 0:
        return math.copysign(1, left) == math.copysign(1, right)
    return left == right


def _descendants(provenance, path):
    return provenance.descendants.get(path, {}) if isinstance(provenance, _SourceIndex) else {}


def _source_changed(before, after, path, *, descendants=False):
    left, right = before.get(path, _MISSING), after.get(path, _MISSING)
    return (not _same(left, right) or
            (descendants and not _same(_descendants(before, path), _descendants(after, path))))


def _change(path, operation, before, after, before_provenance, after_provenance):
    atomic = not (type(before) is dict and type(after) is dict)
    result = {"path": path, "operation": operation,
              "before_present": before is not _MISSING, "after_present": after is not _MISSING,
              "value_changed": not _same(before, after),
              "source_changed": _source_changed(before_provenance, after_provenance, path, descendants=atomic),
              "before_provenance_present": path in before_provenance,
              "after_provenance_present": path in after_provenance}
    if before is not _MISSING:
        result["before"] = deepcopy(before)
    if after is not _MISSING:
        result["after"] = deepcopy(after)
    if path in before_provenance:
        result["before_provenance"] = deepcopy(before_provenance[path])
    if path in after_provenance:
        result["after_provenance"] = deepcopy(after_provenance[path])
    if atomic:
        for label, provenance in (("before", before_provenance), ("after", after_provenance)):
            children = _descendants(provenance, path)
            if children:
                result[label + "_provenance_descendants"] = deepcopy(children)
    return result


def diff_configurations(before, after, *, kind="authored", before_provenance=None,
                        after_provenance=None, before_context=None, after_context=None):
    """Compare supplied documents without resolving or mutating either side.

    Arrays and newly added/removed object subtrees are atomic. Existing object
    pairs recurse by sorted key, using escaped JSON Pointer paths. Provenance
    maps use those exact paths, never ambiguous dotted names. Container source
    changes may be reported separately from their children's value changes.
    Context is caller-supplied comparison evidence (model, schema revision,
    device/input fingerprints, etc.), not newly verified environment state.
    """
    if type(kind) is not str or kind not in {"authored", "resolved"}:
        raise ValueError("Diff kind must be authored or resolved")
    before = _document(before, "before")
    after = _document(after, "after")
    before_provenance = _provenance(before_provenance, "before_provenance")
    after_provenance = _provenance(after_provenance, "after_provenance")
    before_context = _document({} if before_context is None else before_context, "before_context")
    after_context = _document({} if after_context is None else after_context, "after_context")
    used_bytes = 0

    def compare(left, right, sources_before, sources_after):
        changes = []

        def append(path, operation, a, b):
            nonlocal used_bytes
            item = _change(path, operation, a, b, sources_before, sources_after)
            used_bytes += len(_encoded(item))
            if used_bytes > MAX_DIFF_BYTES:
                raise ValueError("Configuration diff exceeds the response byte limit")
            changes.append(item)

        def walk(a, b, path):
            if type(a) is dict and type(b) is dict:
                if _source_changed(sources_before, sources_after, path):
                    append(path, "source_changed", a, b)
                for key in sorted(a.keys() | b.keys()):
                    walk(a.get(key, _MISSING), b.get(key, _MISSING), path + "/" + _escape(key))
            elif a is _MISSING:
                append(path, "added", a, b)
            elif b is _MISSING:
                append(path, "removed", a, b)
            elif not _same(a, b):
                append(path, "changed", a, b)
            elif _source_changed(sources_before, sources_after, path, descendants=True):
                append(path, "source_changed", a, b)

        walk(left, right, "")
        return changes

    changes = compare(before, after, before_provenance, after_provenance)
    context_changes = compare(before_context, after_context, {}, {})
    counts = {operation: sum(item["operation"] == operation for item in changes)
              for operation in ("added", "removed", "changed", "source_changed")}
    counts.update(context=len(context_changes), total=len(changes) + len(context_changes))
    return {"kind": kind, "changes": changes, "context_changes": context_changes,
            "counts": counts, "has_changes": bool(changes or context_changes)}
