"""Pure export of shared Python FieldSpecs into a configuration form contract.

This describes canonical authored literal settings after variable expansion and
alias normalization, before defaults/derived values. It is not a replacement
for resolve_config, nor the schema for a frozen resolved Run.
There is no model creation, filesystem scan, environment expansion or GPU probe.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from src.utils.config_spec import ConfigSpecProvider

from .ui_metadata import build_ui_schema


SCHEMA_VERSION = 1
JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
SUPPORTED_MODES = ("api", "train", "predict", "evaluate", "export")
_JSON_TYPES = {bool: "boolean", int: "integer", float: "number", str: "string",
               list: "array", tuple: "array", dict: "object"}


def _types(python_types, nullable=False):
    result = list(dict.fromkeys(_JSON_TYPES[kind] for kind in python_types))
    # JSON Schema 'number' includes integers. Keep complex unions otherwise.
    if "number" in result and "integer" in result:
        result.remove("integer")
    if nullable:
        result.append("null")
    return result[0] if len(result) == 1 else result


def _field_schema(field):
    result = {"type": _types(field.python_types, field.nullable), "default": field.default,
              "x-field-path": field.path,
              "x-python-types": [kind.__name__ for kind in field.python_types]}
    for attribute, keyword in (("minimum", "minimum"), ("maximum", "maximum"),
                               ("exclusive_minimum", "exclusiveMinimum"),
                               ("exclusive_maximum", "exclusiveMaximum")):
        value = getattr(field, attribute)
        if value is not None:
            result[keyword] = value
    if field.choices is not None:
        result["enum"] = list(field.choices)
        if field.nullable and None not in result["enum"]:
            result["enum"].append(None)
    if field.pattern is not None:
        # FieldSpec patterns are fullmatch constraints; the JSON keyword is a
        # search. Anchor mechanically; Python rejects a trailing newline too.
        result["pattern"] = "^(?:" + field.pattern + ")(?![\\s\\S])"
    if getattr(field, "read_only", False):
        result["readOnly"] = True
    if dict in field.python_types:
        result["additionalProperties"] = field.open_mapping
        if not field.open_mapping:
            result["properties"] = {}
    if list in field.python_types or tuple in field.python_types:
        # No inference from a sample/default element: unconstrained legacy
        # lists remain unconstrained until their Python rules explicitly change.
        result["items"] = {} if field.item_types is None else {"type": _types(field.item_types)}
    return result


def export_schema(model_name, mode="train", *, pipeline_revision):
    """Return a fresh serializable descriptor with a deterministic content hash.

    pipeline_revision is a required opaque caller-owned revision/fingerprint.
    This pure exporter does not claim to inspect source code or Git. P1-07's
    service must supply its trusted revision and perform authoritative resolve.
    """
    if not isinstance(mode, str) or mode not in SUPPORTED_MODES:
        raise ValueError("Unsupported configuration schema mode")
    if not isinstance(pipeline_revision, str) or not pipeline_revision.strip():
        raise ValueError("pipeline_revision must be a nonblank caller-supplied revision")
    provider = ConfigSpecProvider(model_name)
    nodes = {path: _field_schema(field) for path, field in provider.fields.items()}
    for path, node in nodes.items():
        if not path:
            continue
        parent, _, key = path.rpartition(".")
        nodes[parent]["properties"][key] = node
    root = nodes[""]
    root["$schema"] = JSON_SCHEMA_DIALECT
    root["$comment"] = ("Canonical authored configuration, not resolved snapshots. Defaults are annotations; "
                        "raw YAML aliases and ${variables} require server preprocessing. Merge, Python "
                        "representation and semantic rules require server validation.")
    rules = deepcopy(provider.server_rules(mode))
    rules.append({"id": "python-representation", "paths": [], "kind": "representation",
        "description": "Python distinguishes int from float, rejects boolean numeric values and validates finite "
                       "scalars. JSON Schema integer accepts integral floats; canonical JSON has no tuples, "
                       "non-string mapping keys or non-finite numbers. Final Python validation is required."})
    result = {"schema_version": SCHEMA_VERSION, "model_name": model_name, "mode": mode,
              "pipeline_revision": pipeline_revision, "schema_scope": "canonical_authored",
              "input_contract": {"phase": "after_variable_expansion_and_alias_canonicalization",
                                 "accepts_raw_yaml_templates": False,
                                 "defaults_are_annotations": True},
              "json_schema": root, "defaults": provider.defaults, "ui_schema": build_ui_schema(provider),
              "server_validation": {"required": True, "entrypoint": "src.utils.config.resolve_config",
                                    "rules": rules}}
    encoded = json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    result["schema_hash"] = hashlib.sha256(encoded).hexdigest()
    return result
