"""Authoritative resolution and presentation data, executed in a short helper.

Only the existing resolver validates training semantics. Transport limits and
finite JSON restrictions protect the Web protocol, not the CLI configuration.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import warnings

import yaml

from src.utils import config
from src.utils.config_spec import ConfigSpecProvider

from .schema import SUPPORTED_MODES


MAX_REQUEST_BYTES = 512 * 1024
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_NODES = 20000
MAX_DEPTH = 32


class InputProblem(ValueError):
    def __init__(self, code, message, path=""):
        super().__init__(message)
        self.code, self.path = code, path


def json_bytes(value):
    """Bounded JSON-compatible representation; reject YAML cycles/tags/NaN."""
    nodes = 0
    ancestors = set()

    def visit(item, depth):
        nonlocal nodes
        nodes += 1
        if nodes > MAX_NODES or depth > MAX_DEPTH:
            raise InputProblem("CONFIGURATION_TOO_COMPLEX", "Configuration exceeds the transport complexity limit")
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float and math.isfinite(item):
            return
        if type(item) not in (dict, list):
            raise InputProblem("UNSUPPORTED_CONFIG_VALUE", "Web configuration requires finite JSON values with string keys")
        if id(item) in ancestors:
            raise InputProblem("UNSUPPORTED_CONFIG_VALUE", "Recursive configuration values cannot be represented by the Web protocol")
        ancestors.add(id(item))
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise InputProblem("UNSUPPORTED_CONFIG_VALUE", "Web configuration requires string object keys")
            children = item.values()
        else:
            children = item
        for child in children:
            visit(child, depth + 1)
        ancestors.remove(id(item))

    visit(value, 0)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _pointer(parts):
    return "".join("/" + part.replace("~", "~0").replace("/", "~1") for part in parts)


def _lookup(tree, parts, default=config.MISSING):
    for part in parts:
        if not isinstance(tree, dict) or part not in tree:
            return default
        tree = tree[part]
    return tree


def _leaves(value, parts=()):
    if isinstance(value, dict) and value:
        for key, child in value.items():
            yield from _leaves(child, (*parts, key))
    else:
        yield parts, value


def _apply(tree, overrides, model_name=None):
    result = deepcopy(tree)
    for path, value in overrides.items():
        if model_name is not None:
            value = config.expand_variables(value, model_name)
        existing = config.get_path(result, path)
        if isinstance(value, dict) and isinstance(existing, dict):
            value = config.merge_configs(value, existing)
        config.set_path(result, path, value)
    return result


def _canonical_template(raw):
    """Move aliases after authoritative validation, preserving variable text.

    Re-validating unexpanded aliases would incorrectly reject values that the
    resolver proved equivalent after expansion. The order/move operation uses
    the existing alias table and helpers; no business validation is introduced.
    """
    result = deepcopy(raw)
    for old, new in config.ALIASES.items():
        value = config._pop_path(result, old)
        if value is not config.MISSING:
            config.set_path(result, new, value)
    for container in ("loader", "metrics"):
        if result.get(container) == {}:
            result.pop(container)
    return result


def _diagnose(candidate, provider):
    """Use the same FieldSpecs to locate field errors; no message parsing."""
    details = []

    def walk(value, path, parts):
        field = provider.fields[path]
        try:
            field.check_type(value)
            field.check_constraints(value)
        except (TypeError, ValueError):
            details.append({"path": _pointer(parts), "code": "FIELD_INVALID",
                            "message": "Value does not satisfy the shared Python field specification.",
                            "related_paths": []})
            return
        if isinstance(value, dict) and not field.open_mapping:
            declared_children = field.default
            for key, child in value.items():
                child_path = path + "." + key if path else key
                child_parts = (*parts, key)
                if key not in declared_children:
                    details.append({"path": _pointer(child_parts), "code": "UNKNOWN_FIELD",
                                    "message": "This field is not declared for the selected model.", "related_paths": []})
                elif len(details) < 32:
                    walk(child, child_path, child_parts)

    walk(candidate, "", ())
    return details[:32]


def _provenance(resolved, raw, canonical_template, canonical_literal, overrides, defaults):
    override_tree = _apply({}, overrides)
    result = {}
    for parts, effective in _leaves(resolved):
        overridden = _lookup(override_tree, parts)
        authored = _lookup(canonical_template, parts)
        literal = _lookup(canonical_literal, parts)
        default = _lookup(defaults, parts)
        source = "override" if overridden is not config.MISSING else "authored" if authored is not config.MISSING else "defaults"
        before = literal if literal is not config.MISSING else default
        changed = before is config.MISSING or type(before) is not type(effective) or before != effective
        expanded = (authored is not config.MISSING and literal is not config.MISSING
                    and (type(authored) is not type(literal) or authored != literal))
        result[_pointer(parts)] = {"source": source, "normalized": bool(changed or expanded),
                                  "derived": bool(changed), "managed": False}
    return result


def _failure(code, message, *, errors=None, captured=()):
    return {"valid": False, "errors": errors or [{"path": "", "code": code, "message": message, "related_paths": []}],
            "warnings": [{"code": "CONFIGURATION_WARNING", "message": str(item.message)[:1024]} for item in captured],
            "diagnostics_complete": False}


def _failure_inputs(result, raw, overrides, provider, mode, *, overrides_parsed=False,
                    model_name=None, original_overrides=None):
    """Preserve editable input even when it is not a valid training config."""
    try:
        json_bytes(raw)
        json_bytes(overrides)
        result.update(authored=deepcopy(raw), overrides=deepcopy(overrides if original_overrides is None else original_overrides))
        if overrides_parsed:
            result["canonical_overrides"] = deepcopy(overrides)
            try:
                # Contradictory aliases or unresolved variables have no safe
                # canonical interpretation yet. Preserve the original input,
                # rather than silently selecting one side for an authored diff.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    config.canonicalize(config.expand_variables(raw, model_name))
                result["canonical_authored"] = _apply(_canonical_template(raw), overrides)
            except (ValueError, TypeError, AttributeError):
                pass
        if provider is not None and all(item["path"] == "" for item in result["errors"]):
            result["candidate_related_rules"] = provider.server_rules(mode)
    except (InputProblem, ValueError, TypeError, RecursionError):
        pass
    return result


def resolve_document(request):
    """Resolve one explicit request, returning a finite JSON response.

    The result is configuration validation, not file/device/weight preflight.
    Authored YAML and overrides stay separate until the real resolver runs.
    """
    captured = []
    candidate = provider = None
    overrides_parsed = False
    try:
        if type(request) is not dict or set(request) - {"model_name", "mode", "authored", "yaml_text", "overrides"}:
            raise InputProblem("INVALID_CONFIGURATION_REQUEST", "Supply one supported configuration request")
        if len(json_bytes(request)) > MAX_REQUEST_BYTES:
            raise InputProblem("CONFIGURATION_TOO_LARGE", "Configuration request exceeds its byte limit")
        model_name, mode = request.get("model_name"), request.get("mode", "train")
        if type(model_name) is not str or type(mode) is not str or mode not in SUPPORTED_MODES:
            raise InputProblem("INVALID_CONFIGURATION_REQUEST", "Select a supported model and mode")
        try:
            provider = ConfigSpecProvider(model_name)
        except (TypeError, ValueError):
            raise InputProblem("UNKNOWN_MODEL", "Select a declared configuration model") from None
        yaml_text, authored = request.get("yaml_text"), request.get("authored")
        if yaml_text is not None and authored is not None:
            raise InputProblem("INVALID_CONFIGURATION_REQUEST", "Supply authored values or YAML text, not both")
        if yaml_text is not None:
            if type(yaml_text) is not str:
                raise InputProblem("INVALID_CONFIGURATION_REQUEST", "YAML input must be text")
            try:
                raw = yaml.load(yaml_text, Loader=config.ConfigLoader)
            except (yaml.YAMLError, ValueError, TypeError, RecursionError):
                raise InputProblem("YAML_INVALID", "YAML could not be parsed; check duplicate keys and syntax") from None
            raw = {} if raw is None else raw
        else:
            raw = {} if authored is None else deepcopy(authored)
        if type(raw) is not dict:
            raise InputProblem("YAML_MAPPING_REQUIRED", "Configuration input must be a mapping")
        json_bytes(raw)
        overrides = request.get("overrides", {})
        if overrides is None:
            overrides = {}
        if type(overrides) is not dict or any(type(path) is not str or not path or "=" in path or any(not part for part in path.split(".")) for path in overrides):
            raise InputProblem("INVALID_OVERRIDES", "Overrides must map complete dotted field paths to values")
        # Use the real CLI --set path, including alias/canonical collision
        # checks. The named-shortcut helper assumes unique predefined aliases
        # and would otherwise overwrite two conflicting external dictionary keys.
        original_overrides = deepcopy(overrides)
        try:
            overrides = config.parse_overrides([
                path + "=" + json.dumps(value, ensure_ascii=False, allow_nan=False)
                for path, value in overrides.items()])
        except (ValueError, TypeError, yaml.YAMLError):
            raise InputProblem("INVALID_OVERRIDES", "Explicit override paths overlap or alias values conflict") from None
        overrides_parsed = True
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            # Do not use the pre-merged template here: that would erase explicit
            # override semantics (notably full resume and differential LRs).
            resolved = config.resolve_config(model_name, supplied=raw, overrides=overrides, mode=mode)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            literal = config.canonicalize(config.expand_variables(raw, model_name))
        template = _apply(_canonical_template(raw), overrides)
        literal = _apply(literal, overrides, model_name)
        effective = dict(resolved)
        encoded = json_bytes(effective)
        result = {"valid": True, "errors": [], "warnings": [
                    {"code": "CONFIGURATION_WARNING", "message": str(item.message)[:1024]} for item in captured],
                  "diagnostics_complete": True, "authored": raw, "overrides": original_overrides,
                  "canonical_overrides": deepcopy(overrides),
                  "canonical_authored": template, "canonical_literal": literal,
                  "resolved_config": effective, "config_digest": hashlib.sha256(encoded).hexdigest(),
                  "provenance": _provenance(effective, raw, template, literal, overrides, provider.defaults),
                  "input_provenance": {"kind": "yaml" if yaml_text is not None else "authored",
                      "input_sha256": hashlib.sha256(yaml_text.encode("utf-8") if yaml_text is not None else json_bytes(raw)).hexdigest(),
                      "overrides_sha256": hashlib.sha256(json_bytes(original_overrides)).hexdigest(),
                      "project_root": str(config.PROJECT_ROOT)},
                  "validation_scope": "configuration_only"}
        if len(json_bytes(result)) > MAX_RESPONSE_BYTES:
            raise InputProblem("CONFIGURATION_TOO_LARGE", "Resolved configuration exceeds the response byte limit")
        return result
    except InputProblem as error:
        result = _failure(error.code, str(error), captured=captured)
        return _failure_inputs(result, raw, overrides, provider, mode, overrides_parsed=overrides_parsed,
                               model_name=model_name, original_overrides=locals().get("original_overrides")) if "raw" in locals() and "overrides" in locals() else result
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        if provider is not None and "raw" in locals() and "overrides" in locals():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    canonical = config.canonicalize(config.expand_variables(raw, model_name))
                candidate = _apply(config.merge_configs(canonical, provider.defaults), overrides, model_name)
                details = _diagnose(candidate, provider)
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
                details = []
        else:
            details = []
        result = _failure("CONFIGURATION_INVALID", "Python configuration validation failed; review field requirements and cross-field rules.",
                          errors=details, captured=captured)
        return _failure_inputs(result, raw, overrides, provider, mode, overrides_parsed=overrides_parsed,
                               model_name=model_name, original_overrides=locals().get("original_overrides")) if "raw" in locals() and "overrides" in locals() else result
