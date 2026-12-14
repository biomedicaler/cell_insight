"""Frozen pre-P1-06 configuration behavior, with no model/training execution.

The fixture records normalized result/provenance hashes and exact diagnostics
from the original resolver. It is data, not a second executable validator.
Automatic device selection uses a tiny torch stub; explicit CPU cases never
need an ML package. Paths are normalized solely for portable test evidence.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import warnings

from src.utils import config as current


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).with_name("fixtures") / "configuration_p106_baseline.json"
BASELINE_SOURCE_SHA256 = "f039cede94dc3d853584d1692999552341774e97f80ef073463d678397aa0207"


def cases():
    groups = defaultdict(list)

    def add(group, name, **values):
        groups[group].append({"name": name, **values})

    for model in ("unet", "cellpose"):
        add("defaults", model + "-defaults", operation="defaults", model=model)
        for mode in ("api", "train", "predict", "evaluate", "export"):
            add("modes", model + "-" + mode, model=model, mode=mode,
                supplied={"device": "cpu", "csv": {"csv_path": "data/中文 manifest.csv"}})
    add("modes", "automatic-cpu", supplied={"device": None}, cuda=False)
    add("modes", "automatic-cuda", supplied={"device": None}, cuda=True)
    add("modes", "evaluate-forces-cpu", mode="evaluate", supplied={"device": "cuda:3"})
    add("modes", "export-clears-model-input-weights", mode="export", model="cellpose",
        supplied={"device": "cuda", "model": {"pretrained_model": "weights/a.pth", "hiera_checkpoint": "weights/b.pth"}})
    add("modes", "predict-clears-model-input-weights", mode="predict", model="cellpose",
        supplied={"device": "cpu", "model": {"pretrained_model": "weights/a.pth", "hiera_checkpoint": "weights/b.pth"}})
    add("modes", "train-missing-csv", mode="train")
    add("modes", "unknown-model", model="absent")
    add("modes", "selected-model-conflict", supplied={"device": "cpu", "model": {"name": "cellpose"}})
    add("modes", "pipeline-conflict", supplied={"device": "cpu", "pipeline": {"type": "cellpose"}})
    add("modes", "resolved-object-reuse", operation="reresolve")

    nullable = """device seed experiment.name csv.csv_path csv.secondary_csv csv.data_root
training.epoch_samples training.max_grad_norm training.prefetch_factor
training.optimizer.differential_lr.encoder training.optimizer.differential_lr.decoder
transform.target_size transform.scale_range transform.rescale checkpoint.save_dir
checkpoint.load_checkpoint.path checkpoint.load_checkpoint.resume_epoch logging.log_dir
wandb.name wandb.entity model.pretrained_model model.dino_model_name model.hiera_checkpoint
lr_scheduler.config.max_epochs lr_scheduler.config.target_lr inference.output_dir
inference.checkpoint_path inference.csv_path inference.ensemble.model1_path evaluation.csv_path
evaluation.output_dir export.checkpoint_path export.output_dir export.output_name export.height export.width
training.lora.target_modules training.lora.modules_to_save pipeline.config.tile_bsize""".split()
    for path in nullable:
        add("nullable", path, model="cellpose" if path in {"model.dino_model_name", "model.hiera_checkpoint"} else "unet",
            overrides={path: None})
    for path, value in (("training.batch_size", None), ("training.batch_size", False),
                        ("training.batch_size", 1.0), ("training.batch_size", "2"),
                        ("training.use_amp", 0), ("training.use_amp", None),
                        ("training.optimizer.lr", True), ("training.optimizer.lr", "nan"),
                        ("training.optimizer.lr", float("nan")), ("training.optimizer.lr", float("inf")),
                        ("seed", True), ("seed", 1.0), ("training.epoch_samples", "4"),
                        ("transform.target_size", True), ("transform.target_size", (12, 16)),
                        ("transform.rescale", [None, "arbitrary"]), ("transform.rescale", (1, 2)),
                        ("model.depths", [None, False, "arbitrary", float("nan")]),
                        ("training.lora.target_modules", ["qkv", 1]), ("wandb.tags", []),
                        ("wandb.tags", [False]), ("csv.filter_config", {"x": {"nested": [None, False, 0]}}),
                        ("csv.filter_config", None), ("training.batch_szie", 2), ("training", "invalid")):
        add("types", f"{len(groups['types'])}:{path}", overrides={path: value})

    positives = """training.epochs training.batch_size training.accumulation_steps training.optimizer.lr
csv.repeat cache.maxsize cache.memory_mb validation.frequency early_stopping.patience
checkpoint.save_frequency checkpoint.max_checkpoints logging.step_frequency logging.epoch_frequency
inference.tile_batch_size pipeline.config.tile_bsize export.batch_size export.opset
lr_scheduler.config.step_size lr_scheduler.config.T_max lr_scheduler.config.T_0 lr_scheduler.config.T_mult
training.lora.r training.epoch_samples training.max_grad_norm training.prefetch_factor
training.optimizer.differential_lr.encoder training.optimizer.differential_lr.decoder
lr_scheduler.config.max_epochs export.height export.width visualization.log_frequency visualization.max_images""".split()
    for path in positives:
        add("ranges", path + "-zero", overrides={path: 0})
    for path in ("training.num_workers", "csv.mix_ratio", "training.optimizer.weight_decay",
                 "early_stopping.min_delta", "inference.context_pad", "evaluation.min_pixels", "evaluation.max_plots"):
        add("ranges", path + "-negative", overrides={path: -1})
        add("ranges", path + "-zero", overrides={path: 0})
    for value in (-1, 0, 2**32 - 1, 2**32):
        add("ranges", "seed:" + str(value), overrides={"seed": value})
    for path in ("inference.tile_overlap", "evaluation.threshold", "evaluation.iou_threshold", "evaluation.bad_case_threshold"):
        for value in (-.1, 0, 1, 1.1):
            add("ranges", path + ":" + str(value), overrides={path: value})
    for path in ("transform.degradation.prob", "training.lora.lora_dropout", "lr_scheduler.config.gamma",
                 "model.cnn_encoder_sz", "model.n_channels", "pipeline.config.min_size"):
        add("ranges", "legacy-unrestricted:" + path, overrides={path: -100})

    enums = {
        "training.optimizer.type": ["adam", "adamw", "sgd"], "early_stopping.mode": ["min", "max"],
        "checkpoint.monitor_mode": ["min", "max"], "evaluation.mode": ["instance", "binary"],
        "evaluation.split": ["train", "val", "test"], "inference.weights": ["current", "best"],
        "wandb.mode": ["online", "offline", "disabled"],
        "training.compile_mode": ["default", "reduce-overhead", "max-autotune"],
        "lr_scheduler.type": ["step", "multistep", "exponential", "cosine", "plateau", "cosine_warm_restarts",
                              "linear_with_warmup", "linear_warmup_cosine_decay", "cellpose", "diff_warmup_cosine"],
        "logging.level": ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        "device": ["cpu", "cuda", "cuda:0", "mps"], "data.type": ["csv"],
    }
    for path, values in enums.items():
        for value in [*values, "INVALID"]:
            add("enums", path + ":" + value, overrides={path: value})

    semantic = [
        ("target-list-invalid", {"transform.target_size": [32, -1]}),
        ("target-empty", {"transform.target_size": []}),
        ("target-bool-dimension", {"transform.target_size": [True, 12]}),
        ("betas-bool", {"training.optimizer.betas": [False, .999]}),
        ("betas-length", {"training.optimizer.betas": [.9]}),
        ("betas-one", {"training.optimizer.betas": [.9, 1]}),
        ("quantiles-reversed", {"inference.output_quantiles": [.9, .1]}),
        ("quantiles-bool", {"inference.output_quantiles": [False, 1]}),
        ("amp-conflict", {"training.use_amp": True, "training.use_bfloat16": True}),
        ("aux-missing-path", {"inference.ensemble.enabled": True}),
        ("aux-model-unknown", {"inference.ensemble.model1_type": "absent"}),
        ("aux-unet-unknown-field", {"inference.ensemble.model1_config": {"bsize": 128}}),
        ("aux-cellpose-legacy-negative-bsize", {"inference.ensemble.model1_type": "cellpose", "inference.ensemble.model1_config": {"bsize": -1}}),
        ("prediction-path-mapping", {"evaluation.prediction_dirs": {"a": "output/first", "b": "output/second"}}),
        ("filters-unknown-keys", {"csv.filter_config": {"unregistered_csv_column": ["a", "b"]}}),
        ("checkpoint-path-required", {"checkpoint.load_checkpoint.enabled": True}),
    ]
    for name, overrides in semantic:
        add("semantics", name, overrides=overrides)
    for mode in ("api", "train", "predict", "export", "evaluate"):
        add("semantics", "no-target:" + mode, mode=mode, overrides={"transform.target_size": None})
        add("semantics", "load-no-path:" + mode, mode=mode, overrides={"checkpoint.load_checkpoint.enabled": True})
    add("semantics", "cellpose-bsize-zero", model="cellpose", overrides={"model.bsize": 0})
    add("semantics", "cellpose-tile-mismatch", model="cellpose", overrides={"pipeline.config.tile_bsize": 128})
    add("semantics", "cellpose-target-train-mismatch", model="cellpose", mode="train",
        supplied={"device": "cpu", "csv": {"csv_path": "data/a.csv"}}, overrides={"transform.target_size": [128, 128]})

    parsing = [
        ("scientific", ["training.optimizer.lr=1e-4"]), ("null-false-zero-empty", ["seed=null", "training.use_amp=false", "training.num_workers=0", "wandb.tags=[]"]),
        ("mapping", ["training.optimizer={type: adamw, lr: 1e-4}"]),
        ("duplicate-equal", ["training.batch_size=4", "training.batch_size=4"]),
        ("duplicate-conflict", ["training.batch_size=4", "training.batch_size=8"]),
        ("parent-child", ["training={batch_size: 8}", "training.batch_size=4"]),
        ("child-parent", ["training.batch_size=4", "training={batch_size: 8}"]),
        ("invalid-path", ["training..epochs=2"]), ("missing-equals", ["training.epochs"]),
        ("legacy-set-alias", ["training.learning_rate=0.01"]),
    ]
    for name, items in parsing:
        add("cli", name, operation="parse", items=items)
    add("cli", "named-same", operation="parse", items=["training.batch_size=8"], named={"training.batch_size": 8})
    add("cli", "named-conflict", operation="parse", items=["training.batch_size=4"], named={"training.batch_size": 8})
    add("cli", "parent-mapping-merge", items=["training.optimizer={type: adamw, lr: 1e-4}"])
    add("cli", "aliases-and-warning", supplied={"model": {"device": "cpu"}, "loader": {"batch_size": 9}, "checkpoint": {"save_every_n_epochs": 3}})
    add("cli", "alias-conflict", supplied={"device": "cpu", "model": {"device": "cuda"}})

    for name, content in (("duplicate-key", "seed: 1\nseed: 2\n"), ("empty", ""),
                          ("null-root", "null\n"), ("nonmapping", "[1, 2]\n"),
                          ("science-provenance", "device: cpu\ntraining:\n  optimizer:\n    lr: 1e-4\n"),
                          ("alias-provenance", "model:\n  device: cpu\nloader:\n  batch_size: 9\n")):
        add("yaml", name, yaml=content, items=["training.epochs=7"])
    add("yaml", "variable-expansion", supplied={"device": "cpu", "csv": {"data_root": "${P106_TEST_ROOT}"}, "experiment": {"name": "${model_name}"}})
    add("yaml", "missing-variable", supplied={"device": "cpu", "experiment": {"name": "${P106_MISSING_VARIABLE}"}})
    add("yaml", "data-root-default")
    add("yaml", "data-root-relative", overrides={"csv.data_root": "data/中文 root"})
    add("yaml", "config-and-supplied-conflict", yaml="device: cpu\n", supplied={"device": "cpu"})
    for relative in ("configs/unet.yaml", "configs/unet_cnnnet.yaml", "configs/cellpose_sam2.yaml",
                     "src/models/unet/config.yaml", "src/models/cellpose/config.yaml"):
        add("yaml", "repository:" + relative, repository_yaml=relative,
            model="cellpose" if "cellpose" in relative else "unet", mode="train", overrides={"device": "cpu"})

    fixed = {"device": "cpu", "training": {"optimizer": {"differential_lr": {"enabled": True, "encoder": .01, "decoder": .1}}}}
    add("optimization", "differential-leaf-conflict", supplied=fixed, items=["training.optimizer.lr=0.2"])
    add("optimization", "differential-mapping-conflict", supplied=fixed, items=["training.optimizer={lr: 0.2}"])
    add("optimization", "differential-null-derive", supplied=fixed, items=["training.optimizer.lr=0.2", "training.optimizer.differential_lr.encoder=null", "training.optimizer.differential_lr.decoder=null"])
    add("optimization", "differential-fixed-explicit", supplied=fixed, items=["training.optimizer.lr=0.2", "training.optimizer.differential_lr.encoder=0.03", "training.optimizer.differential_lr.decoder=0.2"])
    add("optimization", "scheduler-derived", overrides={"training.epochs": 37, "training.optimizer.lr": .02})
    add("optimization", "scheduler-explicit", overrides={"training.epochs": 37, "lr_scheduler.config.max_epochs": 12, "lr_scheduler.config.target_lr": .03})
    add("optimization", "worker-zero", overrides={"training.num_workers": 0})
    add("optimization", "worker-null-prefetch", overrides={"training.prefetch_factor": None})
    resume = {"device": "cpu", "checkpoint": {"load_checkpoint": {"enabled": True, "path": "resume.pth", "load_optimizer": True}}}
    for path, value in (("training.optimizer.lr", .2), ("training.lora.enabled", True), ("lr_scheduler.type", "cosine")):
        add("optimization", "resume-cli:" + path, supplied=resume, overrides={path: value})
    add("optimization", "resume-auto-epoch", supplied=resume, overrides={"checkpoint.load_checkpoint.resume_epoch": None})
    add("optimization", "weights-only-optimization", supplied={"device": "cpu", "checkpoint": {"load_checkpoint": {"enabled": True, "path": "resume.pth"}}}, overrides={"training.optimizer.lr": .2})
    add("optimization", "saved-optimizer-conflict", operation="resume", saved_change={"training.optimizer.lr": .2}, load_optimizer=True)
    add("optimization", "saved-optimizer-weights-only", operation="resume", saved_change={"training.optimizer.lr": .2})
    add("optimization", "saved-scheduler-conflict", operation="resume", saved_change={"lr_scheduler.enabled": True}, load_scheduler=True)
    add("optimization", "legacy-no-config", operation="resume", empty_saved=True, load_optimizer=True)
    return dict(groups)


def normalized(value, directory):
    if isinstance(value, dict):
        return {key: normalized(child, directory) for key, child in value.items()}
    if isinstance(value, tuple):
        return {"$tuple": [normalized(child, directory) for child in value]}
    if isinstance(value, list):
        return [normalized(child, directory) for child in value]
    if isinstance(value, bytes):
        return {"$bytes": value.hex()}
    if isinstance(value, str):
        for path, token in ((ROOT, "<PROJECT_ROOT>"), (directory, "<CASE_ROOT>")):
            value = value.replace(str(path), token).replace(path.as_posix(), token)
        return value.replace("\\", "/")
    if isinstance(value, float) and not math.isfinite(value):
        return {"$float": repr(value)}
    return value


def digest(value, directory):
    return hashlib.sha256(json.dumps(normalized(value, directory), ensure_ascii=False,
        sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def evaluate(module, case, directory):
    case = copy.deepcopy(case)
    calls = []
    torch = types.ModuleType("torch")
    def available():
        calls.append("cuda.is_available")
        return case.get("cuda", False)
    torch.cuda = types.SimpleNamespace(is_available=available)
    with patch.dict("sys.modules", {"torch": torch}), patch.dict(os.environ, {"P106_TEST_ROOT": "data/中文 root"}), \
            warnings.catch_warnings(record=True) as observed:
        os.environ.pop("P106_MISSING_VARIABLE", None)
        warnings.simplefilter("always")
        try:
            operation = case.get("operation", "resolve")
            model = case.get("model", "unet")
            if operation == "defaults":
                result = module.code_defaults(model)
            elif operation == "parse":
                result = module.parse_overrides(case.get("items"), case.get("named"))
            elif operation == "resume":
                result = module.resolve_config(model, {"device": "cpu"})
                saved = copy.deepcopy(dict(result))
                for path, value in case.get("saved_change", {}).items():
                    module.set_path(saved, path, value)
                module.validate_resume_config(result, None if case.get("empty_saved") else saved,
                    case.get("load_optimizer", False), case.get("load_scheduler", False))
                result = {"validated": True}
            else:
                arguments = {"mode": case.get("mode", "api")}
                if "yaml" in case:
                    source = directory / "experiment.yaml"
                    source.write_text(case["yaml"], encoding="utf-8")
                    arguments["config_path"] = source
                    if "supplied" in case:
                        arguments["supplied"] = case["supplied"]
                elif "repository_yaml" in case:
                    arguments["config_path"] = ROOT / case["repository_yaml"]
                else:
                    arguments["supplied"] = case.get("supplied", {"device": "cpu"})
                if "overrides" in case:
                    arguments["overrides"] = case["overrides"]
                elif "items" in case:
                    arguments["overrides"] = module.parse_overrides(case["items"])
                supplied_before = copy.deepcopy(arguments.get("supplied"))
                overrides_before = copy.deepcopy(arguments.get("overrides"))
                result = module.resolve_config(model, **arguments)
                reused = None
                if operation == "reresolve":
                    reused = module.resolve_config(model, result) is result
                result = {"resolved": dict(result), "supplied": result.supplied, "overrides": result.overrides,
                    "source": result.source, "input_bytes": result.input_bytes, "reused": reused,
                    "caller_supplied_before": supplied_before, "caller_supplied_after": arguments.get("supplied"),
                    "caller_overrides_before": overrides_before, "caller_overrides_after": arguments.get("overrides")}
            record = {"result_sha256": digest(result, directory)}
        except Exception as error:
            record = {"exception": type(error).__name__, "message": normalized(str(error), directory)}
        record["warnings"] = [{"type": type(item.message).__name__, "message": normalized(str(item.message), directory)} for item in observed]
        record["device_probe_calls"] = calls
        return record


class ConfigurationCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.groups = cases()

    def compare(self, group):
        with tempfile.TemporaryDirectory(prefix="cellinsight configuration baseline ") as temporary:
            directory = Path(temporary).resolve()
            for case in self.groups[group]:
                with self.subTest(case=case["name"]):
                    self.assertEqual(evaluate(current, case, directory), self.fixture["groups"][group][case["name"]])

    def test_fixture_covers_exact_case_inventory_and_records_original_source(self):
        self.assertEqual(self.fixture["source_sha256"], BASELINE_SOURCE_SHA256)
        self.assertEqual(set(self.fixture["groups"]), set(self.groups))
        for group, values in self.groups.items():
            self.assertEqual(set(self.fixture["groups"][group]), {case["name"] for case in values})

    def test_defaults_are_unchanged(self): self.compare("defaults")
    def test_models_modes_provenance_and_device_probe_are_unchanged(self): self.compare("modes")
    def test_nullable_fields_are_unchanged(self): self.compare("nullable")
    def test_types_and_unconstrained_lists_are_unchanged(self): self.compare("types")
    def test_ranges_and_unrestricted_fields_are_unchanged(self): self.compare("ranges")
    def test_enumerations_are_unchanged(self): self.compare("enums")
    def test_complex_semantics_and_dynamic_mappings_are_unchanged(self): self.compare("semantics")
    def test_cli_parser_aliases_and_mapping_overrides_are_unchanged(self): self.compare("cli")
    def test_yaml_input_bytes_warnings_and_path_resolution_are_unchanged(self): self.compare("yaml")
    def test_differential_lr_scheduler_and_resume_are_unchanged(self): self.compare("optimization")


if __name__ == "__main__":
    unittest.main()
