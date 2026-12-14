"""Configuration orchestration; no training rule table or Pipeline execution.

Only explicit resolve/validate/export/save actions invoke the bounded helper.
Presets are one authored YAML input, never an additional configuration layer.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import PureWindowsPath, PurePosixPath
import threading

import yaml

from .diff import diff_configurations
from .helper import ConfigurationResolver
from .presets import PresetStore
from .revision import RevisionGuard
from .schema import export_schema


class ConfigurationError(ValueError):
    def __init__(self, code, message, *, status=400, details=None):
        super().__init__(message)
        self.code, self.status, self.details = code, status, details or []


def _remove_path(document, parts):
    parent = document
    ancestors = []
    for key in parts[:-1]:
        if not isinstance(parent, dict) or key not in parent:
            return False
        ancestors.append((parent, key))
        parent = parent[key]
    if not isinstance(parent, dict) or parts[-1] not in parent:
        return False
    del parent[parts[-1]]
    for container, key in reversed(ancestors):
        if container[key] == {}:
            del container[key]
        else:
            break
    return True


def _template(result, *, include_resume=False):
    # Never reconstruct authored values from a resolved snapshot: doing so
    # would pin automatic devices, generated output paths and derived LRs.
    authored = deepcopy(result["canonical_authored"])
    omitted = []
    if not include_resume and _remove_path(authored, ("checkpoint", "load_checkpoint")):
        omitted.append("/checkpoint/load_checkpoint")
    # The current helper does not generate managed output settings. This
    # provenance boundary also prevents future trusted managed projections
    # from silently becoming reusable experiment inputs.
    for pointer, origin in result.get("provenance", {}).items():
        if isinstance(origin, dict) and origin.get("source") == "workbench-managed":
            parts = [part.replace("~1", "/").replace("~0", "~") for part in pointer.split("/")[1:]]
            if parts and _remove_path(authored, parts):
                omitted.append(pointer)
    warnings = []
    def inspect(value, pointer=""):
        if isinstance(value, dict):
            for key, child in value.items():
                inspect(child, pointer + "/" + key.replace("~", "~0").replace("/", "~1"))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                inspect(child, pointer + "/" + str(index))
        elif isinstance(value, str) and (PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute()):
            warnings.append({"path": pointer, "code": "LOCAL_PATH_REQUIRES_PREFLIGHT",
                             "message": "An explicitly authored local path is retained; recheck it in the target environment.",
                             "related_paths": []})
    inspect(authored)
    return authored, omitted, warnings


class ConfigurationService:
    def __init__(self, workspace, *, gate=None, runner=None, revision_guard=None, presets=None):
        self.gate = gate
        self.runner = runner or ConfigurationResolver()
        self.revisions = revision_guard or RevisionGuard()
        self.presets = presets or PresetStore(workspace)
        self._slots = threading.BoundedSemaphore(2)

    def _ready(self):
        if self.gate:
            self.gate()
        return self.revisions.check()

    def schema(self, model_name, mode="train"):
        revision = self._ready()
        result = export_schema(model_name, mode, pipeline_revision=revision)
        self.revisions.check()
        return result

    def _prepare(self, request):
        request = deepcopy(request)
        schema = self.schema(request["model_name"], request.get("mode", "train"))
        if request.get("schema_hash") != schema["schema_hash"]:
            raise ConfigurationError("SCHEMA_CHANGED", "Configuration schema changed; reload it and resolve again.", status=409)
        source = None
        if request.get("preset_id") is not None:
            if request.get("authored") is not None or request.get("yaml_text") is not None:
                raise ConfigurationError("CONFIGURATION_INPUT_CONFLICT", "Select exactly one authored configuration source.")
            saved = self.presets.get(request["preset_id"])
            source = saved["metadata"]
            request["yaml_text"] = saved["yaml_text"]
        payload = {key: request[key] for key in ("model_name", "mode", "authored", "yaml_text", "overrides")
                   if key in request and request[key] is not None}
        payload.setdefault("mode", "train")
        return payload, schema, source

    def resolve(self, request):
        payload, schema, source = self._prepare(request)
        if not self._slots.acquire(blocking=False):
            raise ConfigurationError("CONFIGURATION_BUSY", "Configuration helpers are busy; retry the explicit action.", status=503)
        try:
            result = self.runner.resolve(payload, expected_revision=schema["pipeline_revision"])
        finally:
            self._slots.release()
        self._ready()  # Reject a result computed while server source changed.
        result = deepcopy(result)
        result.update(schema_version=1, schema_hash=schema["schema_hash"],
                      pipeline_revision=schema["pipeline_revision"], model_name=payload["model_name"], mode=payload["mode"],
                      source={"kind": "preset" if source else "yaml" if "yaml_text" in payload else "authored",
                              "preset": deepcopy(source)})
        if source and source["schema_hash"] != schema["schema_hash"]:
            result.setdefault("warnings", []).append({"path": "", "code": "PRESET_SCHEMA_CHANGED",
                "message": "The saved template used a different schema; these results use the current Python rules.", "related_paths": []})
        return result

    def validate(self, request):
        result = self.resolve(request)
        return {key: result[key] for key in ("valid", "errors", "warnings", "schema_version", "schema_hash",
                "pipeline_revision", "model_name", "mode", "source", "config_digest", "validation_scope",
                "diagnostics_complete", "candidate_related_rules") if key in result}

    @staticmethod
    def _require_valid(result):
        if not result["valid"]:
            raise ConfigurationError("CONFIGURATION_INVALID", "Resolve the reported configuration errors before saving or exporting.",
                                     status=422, details=result.get("errors", []))

    def export(self, request, *, kind="template", include_resume=False):
        if kind not in {"template", "snapshot"} or type(include_resume) is not bool:
            raise ValueError("Invalid configuration export options")
        result = self.resolve(request)
        self._require_valid(result)
        if kind == "template":
            value, omitted, warnings = _template(result, include_resume=include_resume)
        else:
            value, omitted, warnings = deepcopy(result["resolved_config"]), [], []
        return {"kind": kind, "yaml_text": yaml.safe_dump(value, allow_unicode=True, sort_keys=False),
                "configuration": value, "omitted_paths": omitted, "warnings": result.get("warnings", []) + warnings,
                "schema_hash": result["schema_hash"], "pipeline_revision": result["pipeline_revision"],
                "config_digest": result["config_digest"], "digest_scope": "resolved_config"}

    def save_preset(self, request, *, name, description="", include_resume=False):
        if type(include_resume) is not bool:
            raise ValueError("include_resume must be boolean")
        result = self.resolve(request)
        self._require_valid(result)
        template, omitted, warnings = _template(result, include_resume=include_resume)
        self._ready()
        metadata = self.presets.save(name=name, description=description, model_name=result["model_name"],
            mode=result["mode"], authored=template, schema_hash=result["schema_hash"],
            pipeline_revision=result["pipeline_revision"], source_preset_id=request.get("preset_id"))
        return {"metadata": metadata, "omitted_paths": omitted, "warnings": result.get("warnings", []) + warnings}

    def list_presets(self, *, limit=100, offset=0):
        self._ready()
        return self.presets.list(limit=limit, offset=offset)

    def get_preset(self, preset_id):
        self._ready()
        return self.presets.get(preset_id)

    @staticmethod
    def _context(result):
        context = {key: result[key] for key in ("model_name", "mode", "schema_hash", "pipeline_revision", "config_digest") if key in result}
        if "resolved_config" in result:
            context["device"] = result["resolved_config"].get("device")
        if "input_provenance" in result:
            context["input_provenance"] = deepcopy(result["input_provenance"])
        return context

    def diff(self, before, after, *, kind="authored"):
        if kind not in {"authored", "resolved"}:
            raise ValueError("Unsupported configuration diff kind")
        left, right = self.resolve(before), self.resolve(after)
        valid = left["valid"] and right["valid"]
        key = "canonical_authored" if kind == "authored" else "resolved_config"
        result = {"kind": kind, "source": "current_inputs", "valid": valid,
                  "before": {k: left[k] for k in ("valid", "errors", "warnings", "schema_hash", "model_name", "mode")},
                  "after": {k: right[k] for k in ("valid", "errors", "warnings", "schema_hash", "model_name", "mode")}}
        if key not in left or key not in right:
            result["diff_available"] = False
            return result
        result.update(diff_configurations(left[key], right[key], kind=kind,
            before_provenance=left.get("provenance") if kind == "resolved" else None,
            after_provenance=right.get("provenance") if kind == "resolved" else None,
            before_context=self._context(left), after_context=self._context(right)))
        result["diff_available"] = True
        return result

    def diff_snapshots(self, before, after, *, kind="resolved"):
        # Historical snapshots are caller-supplied frozen data, not new inputs.
        # Do not load current defaults, inspect current revision, or resolve.
        if self.gate:
            self.gate()
        result = diff_configurations(before["configuration"], after["configuration"], kind=kind,
            before_provenance=before.get("provenance"), after_provenance=after.get("provenance"),
            before_context=before.get("context"), after_context=after.get("context"))
        return {**result, "source": "supplied_snapshots", "reinterpreted": False}
