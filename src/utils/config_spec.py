"""Shared Python field specifications, without Workbench or ML dependencies.

The defaults tree declares fields and ordinary Python types. This module adds
only constraints that the existing configuration validator already enforced.
Complex shape, cross-field and resolution semantics stay in ``config.py``;
``server_rules`` describes that boundary, it does not implement a second rule
engine. JSON Schema exporters consume these descriptors mechanically.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
import math
import re
from types import MappingProxyType

from .defaults import COMMON_DEFAULTS, MODEL_DEFAULTS


SPEC_VERSION = 1
NULLABLE = frozenset('''device seed experiment.name csv.csv_path csv.secondary_csv csv.data_root
training.epoch_samples training.max_grad_norm training.prefetch_factor
training.optimizer.differential_lr.encoder training.optimizer.differential_lr.decoder
transform.target_size transform.scale_range transform.rescale checkpoint.save_dir
checkpoint.load_checkpoint.path checkpoint.load_checkpoint.resume_epoch logging.log_dir
wandb.name wandb.entity model.pretrained_model model.dino_model_name model.hiera_checkpoint
lr_scheduler.config.max_epochs lr_scheduler.config.target_lr inference.output_dir
inference.checkpoint_path inference.csv_path inference.ensemble.model1_path evaluation.csv_path
evaluation.output_dir export.checkpoint_path export.output_dir export.output_name export.height export.width
training.lora.target_modules training.lora.modules_to_save pipeline.config.tile_bsize'''.split())
NULL_TYPES = MappingProxyType({
    **{path: int for path in ('seed', 'training.epoch_samples', 'training.prefetch_factor',
                             'lr_scheduler.config.max_epochs', 'export.height', 'export.width',
                             'pipeline.config.tile_bsize')},
    **{path: (int, float) for path in ('training.max_grad_norm',
                                     'training.optimizer.differential_lr.encoder',
                                     'training.optimizer.differential_lr.decoder',
                                     'lr_scheduler.config.target_lr')},
})
OPEN_MAPPINGS = frozenset(('csv.filter_config', 'evaluation.prediction_dirs',
                          'inference.ensemble.model1_config'))
_MISSING = object()


def code_defaults(model_name):
    """Fresh defaults; preserve the CLI's selected-model specializations."""
    if model_name not in MODEL_DEFAULTS:
        raise ValueError(f'Unknown model {model_name!r}; expected {list(MODEL_DEFAULTS)}')
    result = copy.deepcopy(COMMON_DEFAULTS)
    result['model'] = copy.deepcopy(MODEL_DEFAULTS[model_name])
    result['pipeline']['type'] = model_name
    if model_name == 'cellpose':
        result['csv'].update(label_type='flow_labels', target_key='flow_path')
    return result


@dataclass(frozen=True)
class FieldSpec:
    """One declared field, including containers; defaults are copy-on-read.

    ``python_types`` is deliberately Python-specific: bool is not an int here,
    integral floats do not satisfy int, and only target_size accepts tuples.
    A JSON exporter must document those representation boundaries rather than
    changing what the CLI accepts. Arrays without item_types remain untyped.
    """
    path: str
    expected_type: type | tuple[type, ...]
    nullable: bool
    _default: object = field(repr=False)
    open_mapping: bool = False
    minimum: int | float | None = None
    exclusive_minimum: int | float | None = None
    maximum: int | float | None = None
    exclusive_maximum: int | float | None = None
    choices: tuple | None = None
    pattern: str | None = None
    item_types: tuple[type, ...] | None = None
    _message: str | None = field(default=None, repr=False)

    @property
    def default(self):
        return copy.deepcopy(self._default)

    @property
    def python_types(self):
        return self.expected_type if isinstance(self.expected_type, tuple) else (self.expected_type,)

    def check_type(self, value):
        if value is None:
            if not self.nullable:
                raise ValueError(f'{self.path} cannot be null')
            return
        if isinstance(value, bool) and self.expected_type is not bool:
            raise ValueError(f'{self.path} has an invalid boolean value')
        if not isinstance(value, self.expected_type):
            raise ValueError(f'{self.path} has invalid type {type(value).__name__}; expected {self.expected_type}')
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{self.path} must be finite')

    def check_constraints(self, value):
        # Nullability/type has already been checked for the complete tree.
        if value is None:
            return
        invalid = ((self.minimum is not None and value < self.minimum)
                   or (self.exclusive_minimum is not None and value <= self.exclusive_minimum)
                   or (self.maximum is not None and value > self.maximum)
                   or (self.exclusive_maximum is not None and value >= self.exclusive_maximum)
                   or (self.choices is not None and value not in self.choices)
                   or (self.pattern is not None and re.fullmatch(self.pattern, value) is None)
                   or (self.item_types is not None and any(not isinstance(item, self.item_types) for item in value)))
        if invalid:
            raise ValueError(self._message)


def _field_spec(path, template):
    expected = NULL_TYPES.get(path, str) if template is None else type(template)
    if expected is float:
        expected = (int, float)
    if path == 'transform.target_size':
        expected = (int, list, tuple)
    if path == 'transform.rescale':
        expected = (int, float, list)
    return FieldSpec(path, expected, path in NULLABLE, copy.deepcopy(template),
                     open_mapping=path in OPEN_MAPPINGS)


def check_tree(value, template, path=''):
    """Legacy tree/type validation, including deliberately opaque mappings.

    This also serves auxiliary model overrides, which historically received
    type/null/unknown-field checks only, not primary-model range semantics.
    """
    spec = _field_spec(path, template)
    if spec.open_mapping:
        if not isinstance(value, dict):
            raise ValueError(f'{path} must be a mapping')
        return
    if value is None:
        spec.check_type(value)
        return
    if isinstance(template, dict):
        if not isinstance(value, dict):
            raise ValueError(f'{path} must be a mapping')
        for key, child in value.items():
            child_path = f'{path}.{key}' if path else key
            if key not in template:
                raise ValueError(f'Unknown configuration field: {child_path}')
            check_tree(child, template[key], child_path)
        return
    spec.check_type(value)


def _get_path(config, path, *, strict=False):
    for key in path.split('.'):
        if not strict and (not isinstance(config, dict) or key not in config):
            return _MISSING
        config = config[key]
    return config


class ConfigSpecProvider:
    """Per-model specification snapshot; construction does no I/O or probing."""
    def __init__(self, model_name):
        self.model_name = model_name
        self._defaults = code_defaults(model_name)
        fields = {}

        def walk(path, value):
            fields[path] = _field_spec(path, value)
            if isinstance(value, dict) and path not in OPEN_MAPPINGS:
                for key, child in value.items():
                    walk(f'{path}.{key}' if path else key, child)
        walk('', self._defaults)
        self._groups = {}

        def add(group, path, message, **constraints):
            fields[path] = replace(fields[path], _message=message, **constraints)
            self._groups.setdefault(group, []).append(path)

        for path in ('model.name', 'pipeline.type'):
            add('selected_model', path, 'Selected model conflicts with model.name / pipeline.type', choices=(model_name,))
        add('data', 'data.type', 'Only data.type=csv is supported', choices=('csv',))
        for path in '''training.epochs training.batch_size training.accumulation_steps training.optimizer.lr
csv.repeat cache.maxsize cache.memory_mb validation.frequency early_stopping.patience
checkpoint.save_frequency checkpoint.max_checkpoints logging.step_frequency logging.epoch_frequency
inference.tile_batch_size pipeline.config.tile_bsize export.batch_size export.opset
lr_scheduler.config.step_size lr_scheduler.config.T_max lr_scheduler.config.T_0 lr_scheduler.config.T_mult
training.lora.r training.epoch_samples training.max_grad_norm training.prefetch_factor
training.optimizer.differential_lr.encoder training.optimizer.differential_lr.decoder
lr_scheduler.config.max_epochs export.height export.width visualization.log_frequency visualization.max_images'''.split():
            add('positive', path, f'{path} must be positive', exclusive_minimum=0)
        for path in ('training.num_workers', 'csv.mix_ratio', 'training.optimizer.weight_decay',
                     'early_stopping.min_delta', 'inference.context_pad', 'evaluation.min_pixels', 'evaluation.max_plots'):
            add('nonnegative', path, f'{path} cannot be negative', minimum=0)
        add('seed', 'seed', 'seed must be null or an integer in [0,2**32)', minimum=0, exclusive_maximum=2**32)
        add('device', 'device', 'device must be null, cpu, cuda[:index], or mps', pattern=r'(cpu|cuda(?::[0-9]+)?|mps)')
        add('logging', 'logging.level', 'logging.level must be DEBUG/INFO/WARNING/ERROR/CRITICAL',
            choices=('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'))
        for path in ('wandb.tags', 'inference.images', 'training.lora.target_modules', 'training.lora.modules_to_save'):
            add('string_lists', path, f'{path} must contain strings', item_types=(str,))
        choices = {
            'training.optimizer.type': ('adam', 'adamw', 'sgd'),
            'early_stopping.mode': ('min', 'max'), 'checkpoint.monitor_mode': ('min', 'max'),
            'evaluation.mode': ('instance', 'binary'), 'evaluation.split': ('train', 'val', 'test'),
            'inference.weights': ('current', 'best'), 'wandb.mode': ('online', 'offline', 'disabled'),
            'training.compile_mode': ('default', 'reduce-overhead', 'max-autotune'),
            'lr_scheduler.type': ('step', 'multistep', 'exponential', 'cosine', 'plateau', 'cosine_warm_restarts',
                                  'linear_with_warmup', 'linear_warmup_cosine_decay', 'cellpose', 'diff_warmup_cosine'),
        }
        for path, options in choices.items():
            add('choices', path, f'{path} must be one of {options}', choices=options)
        for path in ('inference.tile_overlap', 'evaluation.threshold', 'evaluation.iou_threshold', 'evaluation.bad_case_threshold'):
            add('unit_interval', path, f'{path} must be in [0,1]', minimum=0, maximum=1)
        if model_name == 'cellpose':
            add('cellpose_bsize', 'model.bsize', 'model.bsize must be positive', exclusive_minimum=0)
        add('ensemble_model', 'inference.ensemble.model1_type', 'Unknown inference.ensemble.model1_type',
            choices=tuple(MODEL_DEFAULTS))
        self.fields = MappingProxyType(fields)
        self._groups = MappingProxyType({key: tuple(paths) for key, paths in self._groups.items()})

    @property
    def defaults(self):
        return copy.deepcopy(self._defaults)

    def field(self, path):
        return self.fields[path]

    def check_tree(self, value, template=None, path=''):
        check_tree(value, self._defaults if template is None else template, path)

    def validate_group(self, config, group):
        """Run one old validation stage without moving error precedence."""
        strict = group in ('selected_model', 'data', 'seed', 'device', 'logging',
                           'cellpose_bsize', 'ensemble_model')
        for path in self._groups[group]:
            self.fields[path].check_constraints(_get_path(config, path, strict=strict))

    def server_rules(self, mode='api'):
        """Describe Python-only checks/normalization; never duplicate their logic.

        IDs and related paths support schema annotations and later error/UI
        routing. Consumers must call config.resolve_config for authoritative
        validation; none of these descriptors authorize a client-side verdict.
        Unknown modes retain the current CLI behavior rather than narrowing it.
        """
        rules = [
            ('optimizer_betas_shape', ('training.optimizer.betas',), 'validate'),
            ('target_size_shape', ('transform.target_size',), 'validate'),
            ('output_quantiles_order', ('inference.output_quantiles',), 'validate'),
            ('precision_modes', ('training.use_amp', 'training.use_bfloat16'), 'validate'),
            ('auxiliary_model_config', ('inference.ensemble.model1_type', 'inference.ensemble.model1_config'), 'validate'),
            ('auxiliary_model_path', ('inference.ensemble.enabled', 'inference.ensemble.model1_path'), 'validate'),
            ('differential_lr_overrides', ('training.optimizer',), 'resolve'),
            ('derived_defaults', ('pipeline.config.tile_bsize', 'training.optimizer.differential_lr',
                                  'lr_scheduler.config', 'checkpoint.load_checkpoint.resume_epoch'), 'resolve'),
            ('loader_worker_defaults', ('training.num_workers', 'training.prefetch_factor', 'training.persistent_workers'), 'resolve'),
            ('path_and_variable_resolution', ('experiment', 'csv', 'model', 'checkpoint', 'logging',
                                             'inference', 'evaluation', 'export'), 'resolve'),
        ]
        if self.model_name == 'cellpose':
            rules.append(('cellpose_tile_size', ('pipeline.config.tile_bsize', 'model.bsize'), 'validate'))
        if mode == 'train':
            rules.append(('training_target_size', ('transform.target_size', 'model.bsize')
                          if self.model_name == 'cellpose' else ('transform.target_size',), 'validate'))
            rules.append(('training_csv', ('csv.csv_path',), 'validate'))
        if mode in ('train', 'api'):
            rules.append(('checkpoint_load_path', ('checkpoint.load_checkpoint.enabled', 'checkpoint.load_checkpoint.path'), 'validate'))
            rules.append(('resume_optimization_overrides', ('checkpoint.load_checkpoint', 'training.optimizer',
                                                           'training.lora', 'lr_scheduler'), 'resolve'))
        rules.append(('cpu_only_mode' if mode in ('export', 'evaluate') else 'automatic_device', ('device',), 'resolve'))
        if mode in ('predict', 'export'):
            paths = ('model.pretrained_model', 'model.hiera_checkpoint') if self.model_name == 'cellpose' else ('model.pretrained_model',)
            rules.append(('inference_weight_initialization', paths, 'resolve'))
        descriptions = {
            'optimizer_betas_shape': 'Python validates the optimizer beta pair and its component values.',
            'target_size_shape': 'Python validates target dimensions, including the Python tuple input form.',
            'output_quantiles_order': 'Python validates quantile shape, component types and ordering.',
            'precision_modes': 'Python validates compatibility between precision options.',
            'auxiliary_model_config': 'Python validates auxiliary overrides using the selected auxiliary model type tree.',
            'auxiliary_model_path': 'Python checks auxiliary weight input requirements when the ensemble is enabled.',
            'differential_lr_overrides': 'Python resolves differential learning rates and rejects conflicting explicit overrides.',
            'derived_defaults': 'Python fills automatic values after validating authored configuration.',
            'loader_worker_defaults': 'Python normalizes loader options for the selected worker count.',
            'path_and_variable_resolution': 'Python expands supported variables and resolves configured paths against the project context.',
            'cellpose_tile_size': 'Python checks Cellpose model and pipeline tile-size compatibility.',
            'training_target_size': 'Python applies training-specific target-size requirements.',
            'training_csv': 'Python checks the training input manifest requirement.',
            'checkpoint_load_path': 'Python checks the checkpoint path requirement in this mode.',
            'resume_optimization_overrides': 'Python rejects optimization overrides that conflict with full resume.',
            'cpu_only_mode': 'This execution mode resolves the effective device to CPU.',
            'automatic_device': 'Python chooses the available default device when the authored value is null.',
            'inference_weight_initialization': 'Python clears training initialization weights for this execution mode.',
        }
        return [{'id': name, 'description': descriptions[name], 'paths': list(paths), 'phase': phase}
                for name, paths, phase in rules]
