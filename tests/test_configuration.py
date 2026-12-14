"""Configuration precedence and actual CPU execution contracts; no downloads."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import tifffile
import torch
import yaml

from src.models.registry import ModelRegistry
from src.utils.config import (PROJECT_ROOT, code_defaults, parse_overrides, resolve_config,
                              validate_resume_config)
from src.utils.run_record import create_run, finish_run
import train_models


class ConfigurationContracts(unittest.TestCase):
    def test_three_layers_and_no_mutation(self):
        supplied={'device':'cpu','training':{'batch_size':7,'optimizer':{'lr':0.02}}}
        before=copy.deepcopy(supplied)
        config=resolve_config('unet',supplied,overrides=parse_overrides(['training.batch_size=3']))
        self.assertEqual(config['training']['batch_size'],3)
        self.assertEqual(config['training']['optimizer']['lr'],0.02)
        self.assertEqual(config['training']['epochs'],100)
        self.assertEqual(supplied,before)
        self.assertEqual(code_defaults('unet')['training']['batch_size'],4)

    def test_model_yaml_is_never_an_implicit_layer(self):
        with patch('pathlib.Path.read_text',side_effect=AssertionError('implicit read')):
            config=resolve_config('unet',{'device':'cpu'})
            info=ModelRegistry.get_model_info('unet')
        self.assertEqual(config['training']['epochs'],100)
        self.assertEqual(info['config']['training']['epochs'],100)

    def test_null_false_zero_and_lists_are_preserved(self):
        changes=parse_overrides(['seed=null','training.use_amp=false','training.num_workers=0',
                                 'wandb.tags=[]','training.max_grad_norm=null','inference.datasets.train=false'])
        config=resolve_config('unet',{'device':'cpu'},overrides=changes)
        self.assertIsNone(config['seed'])
        self.assertIsNone(config['training']['max_grad_norm'])
        self.assertEqual(config['wandb']['tags'],[])
        self.assertFalse(config['training']['persistent_workers'])
        self.assertIsNone(config['training']['prefetch_factor'])
        self.assertFalse(config['inference']['datasets']['train'])

    def test_unknown_type_null_and_range_fail_before_execution(self):
        for item, message in [('training.batch_szie=8','Unknown'),('training.batch_size=null','null'),
                              ('training.batch_size=false','boolean'),('training.batch_size=0','positive'),
                              ('training.optimizer.lr=nan','invalid type'),('seed=-1','seed')]:
            with self.subTest(item=item),self.assertRaisesRegex(ValueError,message):
                resolve_config('unet',{'device':'cpu'},overrides=parse_overrides([item]))

    def test_cli_shortcuts_and_set_conflicts(self):
        self.assertEqual(parse_overrides(['training.batch_size=8'],{'training.batch_size':8}),{'training.batch_size':8})
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            parse_overrides(['training.batch_size=4'],{'training.batch_size':8})
        with self.assertRaisesRegex(ValueError,'Overlapping'):
            parse_overrides(['training={batch_size: 8}','training.batch_size=4'])

    def test_mapping_overrides_scientific_numbers_and_duplicate_yaml_keys(self):
        config=resolve_config('unet',{'device':'cpu'},overrides=parse_overrides([
            'training.optimizer={type: adamw, lr: 1e-4}']))
        self.assertEqual(config['training']['optimizer']['type'],'adamw')
        self.assertEqual(config['training']['optimizer']['lr'],0.0001)
        self.assertEqual(config['training']['optimizer']['weight_decay'],0.0001)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'bad.yaml'
            path.write_text('seed: 1\nseed: 2\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Duplicate YAML key'):
                resolve_config('unet',config_path=path)

    def test_legacy_aliases_are_normalized_or_conflict(self):
        with self.assertWarns(FutureWarning):
            config=resolve_config('unet',{'model':{'device':'cpu'},'loader':{'batch_size':9},
                'checkpoint':{'save_every_n_epochs':3}})
        self.assertEqual(config['training']['batch_size'],9)
        self.assertEqual(config['checkpoint']['save_frequency'],3)
        self.assertNotIn('loader',config)
        self.assertNotIn('device',config['model'])
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            resolve_config('unet',{'device':'cpu','model':{'device':'cuda'}})

    def test_learning_rate_groups_are_explicit(self):
        supplied={'device':'cpu','training':{'optimizer':{'differential_lr':{'enabled':True,'encoder':0.01,'decoder':0.1}}}}
        with self.assertRaisesRegex(ValueError,'group LRs'):
            resolve_config('unet',supplied,overrides=parse_overrides(['training.optimizer.lr=0.2']))
        with self.assertRaisesRegex(ValueError,'group LRs'):
            resolve_config('unet',supplied,overrides=parse_overrides(['training.optimizer={lr: 0.2}']))
        config=resolve_config('unet',supplied,overrides=parse_overrides([
            'training.optimizer.lr=0.2','training.optimizer.differential_lr.encoder=null',
            'training.optimizer.differential_lr.decoder=null']))
        self.assertAlmostEqual(config['training']['optimizer']['differential_lr']['encoder'],0.02)
        self.assertEqual(config['training']['optimizer']['differential_lr']['decoder'],0.2)

    def test_scheduler_null_tracks_epochs_explicit_value_does_not(self):
        a=resolve_config('unet',{'device':'cpu','training':{'epochs':37}})
        b=resolve_config('unet',{'device':'cpu','training':{'epochs':37},'lr_scheduler':{'config':{'max_epochs':12}}})
        self.assertEqual(a['lr_scheduler']['config']['max_epochs'],37)
        self.assertEqual(b['lr_scheduler']['config']['max_epochs'],12)

    def test_resolved_config_reuse_preserves_identity_and_authored_provenance(self):
        supplied={'device':'cpu','training':{'batch_size':7}}
        overrides={'training.batch_size':2}
        config=resolve_config('unet',supplied,overrides=overrides)
        self.assertIs(resolve_config('unet',config),config)
        self.assertEqual(config.supplied,supplied)
        self.assertEqual(config.overrides,overrides)
        self.assertEqual(config['training']['batch_size'],2)
        self.assertIsNone(config.source)
        self.assertIsNone(config.input_bytes)

    def test_shared_field_migration_does_not_add_new_scalar_or_list_restrictions(self):
        # These fields had type-only validation before P1-06. UI schemas must
        # not independently tighten their ranges or infer item rules from defaults.
        config=resolve_config('unet',{'device':'cpu'},overrides={
            'transform.degradation.prob':2.0,'model.cnn_encoder_sz':-1,
            'transform.rescale':[None,'legacy-untyped-item'],
            'training.lora.target_modules':None})
        self.assertEqual(config['transform']['degradation']['prob'],2.0)
        self.assertEqual(config['model']['cnn_encoder_sz'],-1)
        self.assertEqual(config['transform']['rescale'],[None,'legacy-untyped-item'])
        self.assertIsNone(config['training']['lora']['target_modules'])

    def test_auxiliary_model_mapping_keeps_its_legacy_partial_tree_scope(self):
        config=resolve_config('unet',{'device':'cpu','inference':{'ensemble':{
            'model1_type':'cellpose','model1_config':{'bsize':-1}}}})
        self.assertEqual(config['inference']['ensemble']['model1_config'],{'bsize':-1})
        with self.assertRaisesRegex(ValueError,'invalid boolean'):
            resolve_config('unet',{'device':'cpu','inference':{'ensemble':{
                'model1_type':'cellpose','model1_config':{'bsize':False}}}})

    def test_fixed_model_tile_size_cannot_be_silently_overridden(self):
        with self.assertRaisesRegex(ValueError,'tile_bsize must match'):
            resolve_config('cellpose',{'device':'cpu'},overrides={'pipeline.config.tile_bsize':128})
        config=resolve_config('cellpose',{'device':'cpu','model':{'bsize':128}})
        self.assertEqual(config['pipeline']['config']['tile_bsize'],128)

    def test_paths_are_independent_of_launch_directory(self):
        supplied={'device':'cpu','csv':{'csv_path':'data/example.csv'},'inference':{'output_dir':'outputs/custom'}}
        first=resolve_config('unet',supplied)
        previous=os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                second=resolve_config('unet',supplied)
            finally:
                os.chdir(previous)
        self.assertEqual(first,second)
        self.assertEqual(first['inference']['output_dir'],str(PROJECT_ROOT/'outputs/custom'))

    def test_snapshots_record_input_cli_and_effective_values_independently(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/'experiment.yaml'
            source.write_text(yaml.safe_dump({'device':'cpu','training':{'batch_size':7},
                'experiment':{'output_dir':str(root/'runs')}}),encoding='utf-8')
            original=source.read_bytes()
            runs=[]
            for _ in range(2):
                config=resolve_config('unet',config_path=source,overrides=parse_overrides(['training.batch_size=2']))
                run=create_run(config,'train',['train_models.py','--set','training.batch_size=2'])
                runs.append(run)
                actual=yaml.safe_load((run/'resolved_config.yaml').read_text(encoding='utf-8'))
                self.assertEqual(actual['training']['batch_size'],2)
                self.assertEqual(actual['checkpoint']['save_dir'],str(run/'checkpoints'))
                self.assertEqual((run/'input_config.yaml').read_bytes(),original)
                metadata=json.loads((run/'run.json').read_text(encoding='utf-8'))
                self.assertEqual(metadata['cli_overrides']['training.batch_size'],2)
                self.assertIn('git',metadata)
                finish_run(run)
            self.assertNotEqual(*runs)
            self.assertEqual(source.read_bytes(),original)

    def test_resume_optimization_conflicts_are_rejected(self):
        supplied={'device':'cpu','checkpoint':{'load_checkpoint':{'enabled':True,'path':'resume.pth','load_optimizer':True}}}
        with self.assertRaisesRegex(ValueError,'Full resume'):
            resolve_config('unet',supplied,overrides=parse_overrides(['training.optimizer.lr=0.2']))
        current=resolve_config('unet',{'device':'cpu'})
        previous=copy.deepcopy(dict(current))
        previous['training']['optimizer']['lr']=0.2
        with self.assertRaisesRegex(ValueError,'training.optimizer.lr'):
            validate_resume_config(current,previous,True,False)
        validate_resume_config(current,previous,False,False)

    def test_unresolved_variables_fail(self):
        with self.assertRaisesRegex(ValueError,'Unresolved'):
            resolve_config('unet',{'device':'cpu','experiment':{'name':'${CONFIG_TEST_MISSING}'}})

    def test_all_repository_experiments_are_independent_valid_inputs(self):
        paths=[PROJECT_ROOT/'src/models/cellpose/config.yaml',PROJECT_ROOT/'src/models/unet/config.yaml',
               *[p for p in (PROJECT_ROOT/'configs').glob('*.yaml') if p.name!='wandb_config.yaml']]
        for path in paths:
            with self.subTest(path=path):
                name=yaml.safe_load(path.read_text(encoding='utf-8'))['model']['name']
                config=resolve_config(name,config_path=path,overrides={'device':'cpu'},mode='train')
                self.assertEqual(config['model']['name'],name)

    def test_cli_defaults_do_not_override_yaml(self):
        import predict,evaluate
        training=train_models.build_parser().parse_args([])
        inference=predict.build_parser().parse_args([])
        evaluation=evaluate.build_parser().parse_args([])
        for value in (training.device,training.output_dir,training.batch_size,inference.device,
                      inference.data_root,evaluation.threshold,evaluation.wandb):
            self.assertIsNone(value)
        self.assertFalse(evaluate.build_parser().parse_args(['--no-wandb']).wandb)

    def test_export_overrides_are_applied_and_snapshotted_before_export(self):
        path=PROJECT_ROOT/'export_onnx/transfer_to_onnx.py'
        spec=importlib.util.spec_from_file_location('config_export',path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/'config.yaml'
            source.write_text(yaml.safe_dump({'model':{'name':'unet'},'device':'cuda',
                'experiment':{'output_dir':str(root/'runs')},'export':{'checkpoint_path':str(root/'weights.pth'),'opset':16,'height':32,'width':32}}),encoding='utf-8')
            with patch.object(sys,'argv',['export','--config',str(source),'--set','export.opset=18']), \
                    patch.object(module.ModelRegistry,'create_model',return_value=torch.nn.Conv2d(1,1,1)), \
                    patch.object(module,'load_checkpoint_weights'), patch.object(module,'export_onnx') as export:
                module.main()
            self.assertEqual(export.call_args.kwargs['opset'],18)
            run=next((root/'runs').iterdir())
            config=yaml.safe_load((run/'resolved_config.yaml').read_text(encoding='utf-8'))
            self.assertEqual(config['device'],'cpu')
            self.assertEqual(config['export']['opset'],18)

    def test_evaluation_yaml_and_generic_cli_reach_evaluator(self):
        import evaluate
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/'eval.yaml'
            source.write_text(yaml.safe_dump({'device':'cpu','experiment':{'output_dir':str(root/'runs')},
                'evaluation':{'csv_path':'data/test.csv','prediction_dirs':{'a':'outputs/a'},
                              'threshold':0.2,'min_pixels':17}}),encoding='utf-8')
            with patch.object(sys,'argv',['evaluate','--config',str(source),'--set','evaluation.threshold=0.8']), \
                    patch.object(evaluate,'evaluate',return_value={'samples':1,'models':{}}) as evaluator:
                evaluate.main()
            self.assertEqual(evaluator.call_args.kwargs['threshold'],0.8)
            self.assertEqual(evaluator.call_args.kwargs['min_pixels'],17)
            run=next((root/'runs').iterdir())
            self.assertEqual(json.loads((run/'run.json').read_text(encoding='utf-8'))['status'],'completed')

    def test_real_cpu_train_checkpoint_and_resume_use_final_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rows=[]
            for i,split in enumerate(['train','train','val']):
                image=root/f'image{i}.tif'; mask=root/f'mask{i}.tif'
                tifffile.imwrite(image,np.arange(32*32,dtype=np.uint16).reshape(32,32))
                tifffile.imwrite(mask,(np.indices((32,32))[0]>16).astype(np.uint8))
                rows.append({'image_path':str(image),'mask_path':str(mask),'split':split})
            csv=root/'data.csv';pd.DataFrame(rows).to_csv(csv,index=False)
            config={'device':'cpu','seed':12,'experiment':{'output_dir':str(root/'runs')},
                    'csv':{'csv_path':str(csv)},'transform':{'target_size':[32,32],'enable_augmentation':False},
                    'training':{'epochs':1,'num_workers':0,'batch_size':2},
                    'checkpoint':{'enabled':True,'save_frequency':1}}
            with patch.object(ModelRegistry,'create_model',side_effect=lambda *args:torch.nn.Conv2d(1,1,1)):
                first=train_models.train_single_model('unet',config,set_values=['training.optimizer.lr=0.003'])
            self.assertNotIn('error',first)
            run=Path(first['run_dir'])
            checkpoint=next((run/'checkpoints').glob('*epoch*.pth'))
            saved=torch.load(checkpoint,weights_only=True)
            self.assertEqual(type(saved['additional_info']['config']),dict)
            self.assertEqual(saved['optimizer_state_dict']['param_groups'][0]['lr'],0.003)
            config['training'].update(epochs=2,optimizer={'lr':0.003})
            with patch.object(ModelRegistry,'create_model',side_effect=lambda *args:torch.nn.Conv2d(1,1,1)):
                second=train_models.train_single_model('unet',config,resume=str(checkpoint))
            self.assertNotIn('error',second)
            state=json.loads((Path(second['run_dir'])/'training_start_state.json').read_text(encoding='utf-8'))
            self.assertEqual(state['start_epoch'],1)
            self.assertEqual(state['global_step'],1)
            self.assertEqual(state['optimizer_groups'][0]['lr'],0.003)
            self.assertNotEqual(first['run_dir'],second['run_dir'])


if __name__=='__main__':
    unittest.main()
