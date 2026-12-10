"""Code defaults < one experiment YAML < explicit CLI; no implicit YAML layers."""
import copy
import math
import os
import re
import warnings
from pathlib import Path
import yaml
from .defaults import COMMON_DEFAULTS, MODEL_DEFAULTS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MISSING = object()


class ConfigLoader(yaml.SafeLoader):
    """Safe YAML with duplicate-key rejection and ordinary scientific notation."""
    def construct_mapping(self, node, deep=False):
        seen=set()
        for key_node, _ in node.value:
            key=self.construct_object(key_node,deep=deep)
            if key in seen:
                raise ValueError(f'Duplicate YAML key {key!r} at line {key_node.start_mark.line+1}')
            seen.add(key)
        return super().construct_mapping(node,deep=deep)


ConfigLoader.add_implicit_resolver('tag:yaml.org,2002:float',
    re.compile(r'^[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][-+]?[0-9]+$'),list('-+0123456789.'))


class ResolvedConfig(dict):
    """Mapping with provenance outside serialized business settings."""
    def __init__(self, values, *, supplied=None, overrides=None, source=None, input_bytes=None):
        super().__init__(values)
        self.supplied = copy.deepcopy(supplied or {})
        self.overrides = copy.deepcopy(overrides or {})
        self.source = source
        self.input_bytes = input_bytes


def merge_configs(base_config, model_config):
    result = copy.deepcopy(model_config)
    for key, value in base_config.items():
        result[key] = (merge_configs(value, result[key])
                       if isinstance(value, dict) and isinstance(result.get(key), dict)
                       else copy.deepcopy(value))
    return result


def get_path(config, path, default=MISSING):
    for key in path.split('.'):
        if not isinstance(config, dict) or key not in config:
            return default
        config = config[key]
    return config


def set_path(config, path, value):
    keys = path.split('.')
    for key in keys[:-1]:
        config = config.setdefault(key, {})
        if not isinstance(config, dict):
            raise ValueError(f'Cannot set {path}: parent is not a mapping')
    config[keys[-1]] = copy.deepcopy(value)


def _pop_path(config, path):
    keys = path.split('.')
    for key in keys[:-1]:
        if not isinstance(config, dict) or key not in config:
            return MISSING
        config = config[key]
    return config.pop(keys[-1], MISSING) if isinstance(config, dict) else MISSING


ALIASES = {
    'model.device':'device', 'training.device':'device',
    'training.learning_rate':'training.optimizer.lr',
    'checkpoint.save_every_n_epochs':'checkpoint.save_frequency',
    'checkpoint.monitor_metric':'checkpoint.monitor',
    'checkpoint.load_checkpoint.load_model':'checkpoint.load_checkpoint.load_weight',
    'transform.preprocessing':'preprocessing', 'transform.enable_cache':'cache.enabled',
    'model.sz':'model.cnn_encoder_sz', 'model.residual_on':'model.cnn_residual_on',
    'model.dino_backbone':'model.dino_model_name', 'csv.mode':'csv.label_type',
    'metrics.enabled':'inference.compute_metrics',
    'metrics.iou_threshold':'evaluation.iou_threshold', 'metrics.min_pixels':'evaluation.min_pixels',
}
for _key in ('batch_size','num_workers','prefetch_factor','persistent_workers','epoch_samples'):
    ALIASES[f'loader.{_key}'] = f'training.{_key}'
for _key in ('csv_path','image_key','target_key','label_type','weight_key','data_root','filter_config'):
    ALIASES[f'data.{_key}'] = f'csv.{_key}'


def canonicalize(config):
    result = copy.deepcopy(config)
    for old, new in ALIASES.items():
        value = _pop_path(result, old)
        if value is MISSING:
            continue
        existing = get_path(result,new)
        if existing is not MISSING and existing != value:
            raise ValueError(f'Conflicting configuration: {old} and {new}')
        warnings.warn(f'{old} is deprecated; use {new}', FutureWarning, stacklevel=2)
        set_path(result,new,value)
    if result.get('loader') == {}:
        result.pop('loader')
    if result.get('metrics') == {}:
        result.pop('metrics')
    return result


def code_defaults(model_name):
    if model_name not in MODEL_DEFAULTS:
        raise ValueError(f'Unknown model {model_name!r}; expected {list(MODEL_DEFAULTS)}')
    result = copy.deepcopy(COMMON_DEFAULTS)
    result['model'] = copy.deepcopy(MODEL_DEFAULTS[model_name])
    result['pipeline']['type'] = model_name
    if model_name == 'cellpose':
        result['csv'].update(label_type='flow_labels',target_key='flow_path')
    return result


def project_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT/path).resolve()


def expand_variables(value, model_name):
    if isinstance(value,dict):
        return {k:expand_variables(v,model_name) for k,v in value.items()}
    if isinstance(value,list):
        return [expand_variables(v,model_name) for v in value]
    if not isinstance(value,str):
        return value
    variables = {**os.environ,'model_name':model_name,'project_root':str(PROJECT_ROOT)}
    def replace(match):
        name=match.group(1)
        if name not in variables:
            raise ValueError(f'Unresolved configuration variable: ${{{name}}}')
        return variables[name]
    return re.sub(r'\$\{([^}]+)\}',replace,value)


def read_experiment(path):
    data = yaml.load(project_path(path).read_text(encoding='utf-8'),Loader=ConfigLoader) if path else {}
    if data is None:
        return {}
    if not isinstance(data,dict):
        raise ValueError('Experiment YAML must contain a mapping')
    return data


def parse_overrides(items=None, named=None):
    values = {}
    for path,value in (named or {}).items():
        if value is not MISSING:
            values[ALIASES.get(path,path)] = value
    for item in items or []:
        path,sep,text = item.partition('=')
        if not sep or not path or any(not part for part in path.split('.')):
            raise ValueError(f'Expected --set path=value, got {item!r}')
        path=ALIASES.get(path,path)
        value=yaml.load(text,Loader=ConfigLoader)
        if path in values and values[path] != value:
            raise ValueError(f'Conflicting CLI values for {path}')
        values[path]=value
    paths=list(values)
    for i,path in enumerate(paths):
        for other in paths[i+1:]:
            if path.startswith(other+'.') or other.startswith(path+'.'):
                raise ValueError(f'Overlapping CLI overrides: {path}, {other}; use leaf paths')
    return values


def _override_leaves(overrides):
    result={}
    def walk(path,value):
        if isinstance(value,dict) and value:
            for key,child in value.items():
                walk(path+'.'+key,child)
        else:
            result[path]=value
    for path,value in overrides.items():
        walk(path,value)
    return result


NULLABLE = set('''device seed experiment.name csv.csv_path csv.secondary_csv csv.data_root
training.epoch_samples training.max_grad_norm training.prefetch_factor
training.optimizer.differential_lr.encoder training.optimizer.differential_lr.decoder
transform.target_size transform.scale_range transform.rescale checkpoint.save_dir
checkpoint.load_checkpoint.path checkpoint.load_checkpoint.resume_epoch logging.log_dir
wandb.name wandb.entity model.pretrained_model model.dino_model_name model.hiera_checkpoint
lr_scheduler.config.max_epochs lr_scheduler.config.target_lr inference.output_dir
inference.checkpoint_path inference.csv_path inference.ensemble.model1_path evaluation.csv_path
evaluation.output_dir export.checkpoint_path export.output_dir export.output_name export.height export.width
training.lora.target_modules training.lora.modules_to_save pipeline.config.tile_bsize'''.split())
NULL_TYPES = {p:int for p in ('seed','training.epoch_samples','training.prefetch_factor',
                             'lr_scheduler.config.max_epochs','export.height','export.width','pipeline.config.tile_bsize')}
NULL_TYPES.update({p:(int,float) for p in ('training.max_grad_norm','training.optimizer.differential_lr.encoder',
                                          'training.optimizer.differential_lr.decoder','lr_scheduler.config.target_lr')})


def _check_tree(value, template, path=''):
    if path in ('csv.filter_config','evaluation.prediction_dirs','inference.ensemble.model1_config'):
        if not isinstance(value,dict):
            raise ValueError(f'{path} must be a mapping')
        return
    if value is None:
        if path not in NULLABLE:
            raise ValueError(f'{path} cannot be null')
        return
    if isinstance(template,dict):
        if not isinstance(value,dict):
            raise ValueError(f'{path} must be a mapping')
        for key,child in value.items():
            p=f'{path}.{key}' if path else key
            if key not in template:
                raise ValueError(f'Unknown configuration field: {p}')
            _check_tree(child,template[key],p)
        return
    expected=NULL_TYPES.get(path,str) if template is None else type(template)
    if expected is float:
        expected=(int,float)
    if path=='transform.target_size':
        expected=(int,list,tuple)
    if path=='transform.rescale':
        expected=(int,float,list)
    if isinstance(value,bool) and expected is not bool:
        raise ValueError(f'{path} has an invalid boolean value')
    if not isinstance(value,expected):
        raise ValueError(f'{path} has invalid type {type(value).__name__}; expected {expected}')
    if isinstance(value,float) and not math.isfinite(value):
        raise ValueError(f'{path} must be finite')


def validate_config(config, model_name, mode='api'):
    _check_tree(config,code_defaults(model_name))
    if config['model']['name']!=model_name or config['pipeline']['type']!=model_name:
        raise ValueError('Selected model conflicts with model.name / pipeline.type')
    if config['data']['type']!='csv':
        raise ValueError('Only data.type=csv is supported')
    positive='''training.epochs training.batch_size training.accumulation_steps training.optimizer.lr
csv.repeat cache.maxsize cache.memory_mb validation.frequency early_stopping.patience
checkpoint.save_frequency checkpoint.max_checkpoints logging.step_frequency logging.epoch_frequency
inference.tile_batch_size pipeline.config.tile_bsize export.batch_size export.opset
lr_scheduler.config.step_size lr_scheduler.config.T_max lr_scheduler.config.T_0 lr_scheduler.config.T_mult
training.lora.r training.epoch_samples training.max_grad_norm training.prefetch_factor
training.optimizer.differential_lr.encoder training.optimizer.differential_lr.decoder
lr_scheduler.config.max_epochs export.height export.width'''.split()
    positive += ['visualization.log_frequency','visualization.max_images']
    for path in positive:
        value=get_path(config,path)
        if value is not None and value<=0:
            raise ValueError(f'{path} must be positive')
    for path in ('training.num_workers','csv.mix_ratio','training.optimizer.weight_decay',
                 'early_stopping.min_delta','inference.context_pad','evaluation.min_pixels','evaluation.max_plots'):
        if get_path(config,path)<0:
            raise ValueError(f'{path} cannot be negative')
    if config['seed'] is not None and not 0<=config['seed']<2**32:
        raise ValueError('seed must be null or an integer in [0,2**32)')
    if config['device'] is not None and not re.fullmatch(r'(cpu|cuda(?::[0-9]+)?|mps)',config['device']):
        raise ValueError('device must be null, cpu, cuda[:index], or mps')
    if config['logging']['level'] not in ('DEBUG','INFO','WARNING','ERROR','CRITICAL'):
        raise ValueError('logging.level must be DEBUG/INFO/WARNING/ERROR/CRITICAL')
    for path in ('wandb.tags','inference.images','training.lora.target_modules','training.lora.modules_to_save'):
        values=get_path(config,path)
        if values is not None and any(not isinstance(v,str) for v in values):
            raise ValueError(f'{path} must contain strings')
    betas=config['training']['optimizer']['betas']
    if len(betas)!=2 or any(type(v) not in (int,float) or not 0<=v<1 for v in betas):
        raise ValueError('training.optimizer.betas must contain two numbers in [0,1)')
    choices={'training.optimizer.type':('adam','adamw','sgd'),
             'early_stopping.mode':('min','max'),'checkpoint.monitor_mode':('min','max'),
             'evaluation.mode':('instance','binary'),'evaluation.split':('train','val','test'),
             'inference.weights':('current','best'),'wandb.mode':('online','offline','disabled'),
             'training.compile_mode':('default','reduce-overhead','max-autotune'),
             'lr_scheduler.type':('step','multistep','exponential','cosine','plateau','cosine_warm_restarts',
                                  'linear_with_warmup','linear_warmup_cosine_decay','cellpose','diff_warmup_cosine')}
    for path,options in choices.items():
        if get_path(config,path) not in options:
            raise ValueError(f'{path} must be one of {options}')
    for path in ('inference.tile_overlap','evaluation.threshold','evaluation.iou_threshold','evaluation.bad_case_threshold'):
        if not 0<=get_path(config,path)<=1:
            raise ValueError(f'{path} must be in [0,1]')
    size=config['transform']['target_size']
    tile=config['pipeline']['config']['tile_bsize']
    if model_name=='cellpose':
        if config['model']['bsize'] <= 0:
            raise ValueError('model.bsize must be positive')
        if tile is not None and tile != config['model']['bsize']:
            raise ValueError('pipeline.config.tile_bsize must match Cellpose model.bsize, or be null for automatic sizing')
    if size is not None:
        dims=[size,size] if isinstance(size,int) else size
        if len(dims)!=2 or any(type(d) is not int or d<=0 for d in dims):
            raise ValueError('transform.target_size must be a positive integer or [height,width]')
        if mode=='train' and model_name=='cellpose' and list(dims)!=[config['model']['bsize']]*2:
            raise ValueError('Cellpose training target_size must match model.bsize')
    elif mode=='train':
        raise ValueError('Training requires transform.target_size; full images use inference tiling')
    q=config['inference']['output_quantiles']
    if len(q)!=2 or any(type(v) not in (int,float) for v in q) or not 0<=q[0]<q[1]<=1:
        raise ValueError('inference.output_quantiles must be [low,high] in [0,1]')
    if config['training']['use_amp'] and config['training']['use_bfloat16']:
        raise ValueError('Choose either FP16 use_amp or use_bfloat16, not both')
    aux=config['inference']['ensemble']
    if aux['model1_type'] not in MODEL_DEFAULTS:
        raise ValueError('Unknown inference.ensemble.model1_type')
    _check_tree(aux['model1_config'],MODEL_DEFAULTS[aux['model1_type']],'model')
    if aux['enabled'] and not aux['model1_path']:
        raise ValueError('Auxiliary model requires inference.ensemble.model1_path')
    if mode=='train' and not config['csv']['csv_path']:
        raise ValueError('Training requires csv.csv_path')
    load=config['checkpoint']['load_checkpoint']
    if mode in ('train','api') and load['enabled'] and not load['path']:
        raise ValueError('checkpoint.load_checkpoint.path is required when enabled')


def resolve_config(model_name, supplied=None, *, config_path=None, overrides=None, mode='api'):
    if isinstance(supplied,ResolvedConfig) and config_path is None and not overrides:
        validate_config(supplied,model_name,mode)
        return supplied
    if config_path is not None and supplied is not None:
        raise ValueError('Provide either config_path or supplied, not both')
    input_bytes=project_path(config_path).read_bytes() if config_path else None
    raw=yaml.load(input_bytes,Loader=ConfigLoader) if config_path else copy.deepcopy(dict(supplied or {}))
    if raw is None:
        raw={}
    if not isinstance(raw,dict):
        raise ValueError('Experiment YAML must contain a mapping')
    raw=expand_variables(raw,model_name)
    config=merge_configs(canonicalize(raw),code_defaults(model_name))
    for path,value in (overrides or {}).items():
        value=expand_variables(value,model_name)
        existing=get_path(config,path)
        if isinstance(value,dict) and isinstance(existing,dict):
            value=merge_configs(value,existing)
        set_path(config,path,value)
    validate_config(config,model_name,mode)
    if config['pipeline']['config']['tile_bsize'] is None:
        config['pipeline']['config']['tile_bsize']=config['model'].get('bsize',256)
    explicit=_override_leaves(overrides or {})
    diff=config['training']['optimizer']['differential_lr']
    if diff['enabled'] and 'training.optimizer.lr' in explicit:
        fixed=[key for key in ('encoder','decoder') if diff[key] is not None]
        if fixed and not all(f'training.optimizer.differential_lr.{key}' in explicit for key in fixed):
            raise ValueError('Base learning-rate override conflicts with fixed group LRs; set encoder/decoder LRs, set them to null, or disable differential_lr')
    load=config['checkpoint']['load_checkpoint']
    resumes=load['enabled'] and (load['resume_epoch'] or load['load_optimizer'] or load['load_lr_scheduler'])
    if mode in ('train','api') and resumes and any(p.startswith(('training.optimizer','lr_scheduler','training.lora')) for p in explicit):
        raise ValueError('Full resume restores optimizer/scheduler state; conflicting CLI optimization overrides are not allowed. Load weights only for a new optimization run.')
    if load['resume_epoch'] is None:
        load['resume_epoch']=bool(load['load_optimizer'] or load['load_lr_scheduler'])
    for key,factor in (('encoder',0.1),('decoder',1.0)):
        if diff[key] is None:
            diff[key]=config['training']['optimizer']['lr']*factor
    scheduler=config['lr_scheduler']['config']
    if scheduler['max_epochs'] is None:
        scheduler['max_epochs']=config['training']['epochs']
    if scheduler['target_lr'] is None:
        scheduler['target_lr']=config['training']['optimizer']['lr']
    if config['training']['num_workers']==0:
        config['training']['prefetch_factor']=None
        config['training']['persistent_workers']=False
    elif config['training']['prefetch_factor'] is None:
        config['training']['prefetch_factor']=2
    if mode in ('export','evaluate'):
        config['device']='cpu'  # These entry points have an explicit CPU-only contract.
    elif config['device'] is None:
        import torch
        config['device']='cuda' if torch.cuda.is_available() else 'cpu'
    if mode in ('predict','export'):
        config['model']['pretrained_model']=None
        if 'hiera_checkpoint' in config['model']:
            config['model']['hiera_checkpoint']=None
    paths='''experiment.output_dir csv.csv_path csv.secondary_csv csv.data_root checkpoint.save_dir
checkpoint.load_checkpoint.path logging.log_dir inference.output_dir inference.checkpoint_path
inference.csv_path inference.ensemble.model1_path evaluation.csv_path evaluation.output_dir
export.checkpoint_path export.output_dir'''.split()
    for path in paths:
        value=get_path(config,path)
        if value is not None:
            set_path(config,path,str(project_path(value)))
    if config['csv']['data_root'] is None:
        config['csv']['data_root']=str(PROJECT_ROOT)
    for key in ('pretrained_model','hiera_checkpoint'):
        value=config['model'].get(key)
        if value and (key=='hiera_checkpoint' or '/' in value or '\\' in value or Path(value).suffix):
            config['model'][key]=str(project_path(value))
    config['inference']['images']=[str(project_path(p)) for p in config['inference']['images']]
    config['evaluation']['prediction_dirs']={k:str(project_path(v)) for k,v in config['evaluation']['prediction_dirs'].items()}
    return ResolvedConfig(config,supplied=raw,overrides=overrides,source=str(project_path(config_path)) if config_path else None,
                          input_bytes=input_bytes)


def model_settings(config):
    result=copy.deepcopy(config['model'])
    result['device']=config['device']
    return result


def add_set_argument(parser):
    parser.add_argument('--set',action='append',default=[],metavar='PATH=VALUE',
                        help='Override any declared field; repeat for multiple fields (YAML value syntax)')


def validate_resume_config(current, saved, load_optimizer, load_scheduler):
    """Reject contradictory optimization settings before loading mutable state."""
    if not saved:
        warnings.warn('Legacy checkpoint has no configuration; optimization compatibility cannot be checked')
        return
    saved = canonicalize(saved)
    paths = []
    if load_optimizer:
        paths += ['training.optimizer', 'training.lora']
    if load_scheduler:
        paths += ['lr_scheduler.enabled']
        if get_path(current,'lr_scheduler.enabled') or get_path(saved,'lr_scheduler.enabled',False):
            paths += ['lr_scheduler.type', 'lr_scheduler.config']
    def compare(old, new, path):
        if isinstance(old, dict) and isinstance(new, dict):
            for key, value in old.items():
                if key in new:
                    compare(value, new[key], path+'.'+key)
        elif old != new:
            raise ValueError(f'Resume configuration conflicts with checkpoint at {path}: {old!r} -> {new!r}; use weights-only initialization for a new optimization run')
    for path in paths:
        old = get_path(saved,path)
        if old is not MISSING:
            compare(old,get_path(current,path),path)
