"""Configuration request envelopes; training parameter rules live in Python."""
from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request
from pydantic import AfterValidator, Field, StrictBool, StrictStr, model_validator

from ..contracts import Contract, JSONObject, SHA256, UUIDString
from ..configuration.service import ConfigurationError
from ..configuration.schema import SUPPORTED_MODES
from ..security import error_response
from ..tasks import TaskServiceUnavailable


def _mode(value):
    if value not in SUPPORTED_MODES:
        raise ValueError("Unsupported configuration mode")
    return value


Mode = Annotated[StrictStr, AfterValidator(_mode)]
Model = Annotated[StrictStr, Field(min_length=1, max_length=128)]


class ConfigurationInput(Contract):
    model_name: Model
    mode: Mode = "train"
    schema_hash: SHA256
    authored: JSONObject | None = None
    yaml_text: Annotated[StrictStr, Field(max_length=262144)] | None = None
    preset_id: UUIDString | None = None
    overrides: JSONObject = Field(default_factory=dict)

    @model_validator(mode="after")
    def single_source(self):
        if sum(value is not None for value in (self.authored, self.yaml_text, self.preset_id)) > 1:
            raise ValueError("Select at most one authored input source")
        return self


class ExportInput(Contract):
    configuration: ConfigurationInput
    kind: Literal["template", "snapshot"] = "template"
    include_resume: StrictBool = False


class PresetInput(Contract):
    configuration: ConfigurationInput
    name: Annotated[StrictStr, Field(min_length=1, max_length=120)]
    description: Annotated[StrictStr, Field(max_length=2000)] = ""
    include_resume: StrictBool = False


class DiffInput(Contract):
    before: ConfigurationInput
    after: ConfigurationInput
    kind: Literal["authored", "resolved"] = "authored"


class Snapshot(Contract):
    configuration: JSONObject
    provenance: JSONObject = Field(default_factory=dict)
    context: JSONObject = Field(default_factory=dict)


class SnapshotDiffInput(Contract):
    before: Snapshot
    after: Snapshot
    kind: Literal["authored", "resolved"] = "resolved"


def router_factory(service):
    router = APIRouter(prefix="/api/v1", tags=["configuration"])

    def invoke(request, operation):
        from ..configuration.helper import HelperUnavailable
        from ..configuration.revision import RevisionChanged
        from ..configuration.presets import PresetNotFound, PresetCorrupt, PresetConflict, PresetValidationError
        try:
            return operation()
        except ConfigurationError as error:
            return error_response(error.status, error.code, str(error), request.state.request_id, error.details)
        except TaskServiceUnavailable:
            return error_response(503, "CONFIGURATION_UNAVAILABLE", "Configuration service is not ready.", request.state.request_id)
        except RevisionChanged:
            return error_response(409, "CONFIGURATION_CODE_CHANGED", "Configuration code changed; restart the backend before resolving again.", request.state.request_id)
        except PresetNotFound:
            return error_response(404, "PRESET_NOT_FOUND", "Preset was not found.", request.state.request_id)
        except PresetCorrupt:
            return error_response(409, "PRESET_CORRUPT", "Preset integrity verification failed.", request.state.request_id)
        except PresetConflict:
            return error_response(409, "PRESET_CONFLICT", "Preset copy could not be committed.", request.state.request_id)
        except PresetValidationError:
            return error_response(422, "PRESET_INVALID", "Preset metadata or content is invalid.", request.state.request_id)
        except HelperUnavailable as error:
            status, message = {
                "CONFIGURATION_HELPER_TIMEOUT": (504, "Configuration helper exceeded its deadline."),
                "CONFIGURATION_HELPER_BUSY": (503, "Configuration helpers are busy; retry the explicit action."),
                "CONFIGURATION_REQUEST_TOO_LARGE": (413, "Configuration request exceeds the supported byte limit."),
                "CONFIGURATION_RESPONSE_TOO_LARGE": (413, "Configuration result exceeds the supported byte limit."),
            }.get(error.code, (503, "Configuration helper is unavailable."))
            code = error.code if error.code in {"CONFIGURATION_HELPER_TIMEOUT", "CONFIGURATION_HELPER_BUSY",
                "CONFIGURATION_REQUEST_TOO_LARGE", "CONFIGURATION_RESPONSE_TOO_LARGE"} else "CONFIGURATION_HELPER_UNAVAILABLE"
            return error_response(status, code, message, request.state.request_id)
        except TimeoutError:
            return error_response(504, "CONFIGURATION_TIMEOUT", "Configuration helper did not complete within its deadline.", request.state.request_id)
        except (ValueError, TypeError):
            return error_response(422, "CONFIGURATION_INPUT_INVALID", "Configuration request cannot be processed.", request.state.request_id)
        except OSError:
            return error_response(503, "CONFIGURATION_IO_FAILED", "Configuration operation could not complete.", request.state.request_id)

    @router.get("/configurations/schema")
    def schema(request: Request, model_name: Model, mode: Mode = "train"):
        return invoke(request, lambda: service.schema(model_name, mode))

    @router.post("/configurations/resolve")
    def resolve(request: Request, body: ConfigurationInput):
        return invoke(request, lambda: service.resolve(body.model_dump(exclude_none=True)))

    @router.post("/configurations/validate")
    def validate(request: Request, body: ConfigurationInput):
        return invoke(request, lambda: service.validate(body.model_dump(exclude_none=True)))

    @router.post("/configurations/export")
    def export(request: Request, body: ExportInput):
        return invoke(request, lambda: service.export(body.configuration.model_dump(exclude_none=True),
            kind=body.kind, include_resume=body.include_resume))

    @router.post("/configurations/diff")
    def diff(request: Request, body: DiffInput):
        return invoke(request, lambda: service.diff(body.before.model_dump(exclude_none=True),
            body.after.model_dump(exclude_none=True), kind=body.kind))

    @router.post("/configurations/diff/snapshots")
    def diff_snapshots(request: Request, body: SnapshotDiffInput):
        return invoke(request, lambda: service.diff_snapshots(body.before.model_dump(), body.after.model_dump(), kind=body.kind))

    @router.post("/configuration-presets", status_code=201)
    def save_preset(request: Request, body: PresetInput):
        return invoke(request, lambda: service.save_preset(body.configuration.model_dump(exclude_none=True),
            name=body.name, description=body.description, include_resume=body.include_resume))

    @router.get("/configuration-presets")
    def list_presets(request: Request, limit: Annotated[int, Query(ge=1, le=200)] = 100,
                     offset: Annotated[int, Query(ge=0)] = 0):
        return invoke(request, lambda: service.list_presets(limit=limit, offset=offset))

    @router.get("/configuration-presets/{preset_id}")
    def get_preset(preset_id: UUIDString, request: Request):
        return invoke(request, lambda: service.get_preset(preset_id))

    return router
