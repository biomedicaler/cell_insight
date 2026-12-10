"""CPU contracts for the simplified train/infer/model boundaries; no downloads."""
import copy
import json
import os
import pickle
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import tifffile
import torch
from src.models.registry import ModelRegistry
from src.inference.predictor import Predictor
from src.dataloader.csv_dataset import CSVDataset, ThreadSafeLRUCache
from src.dataloader.csv_data_manager import CSVDataManager
from src.dataloader.preprocessing import preprocess_image
from src.training.experiment_logger import ExperimentLogger
from src.evaluation.instance_metrics import InstanceMetrics


class PixelModel(torch.nn.Module):
    """Spatial identity with a parameter so device/dtype/weight loading are real."""
    def __init__(self, channels=1):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.ones(1))
        self.channels = channels
        self.bsize = 32

    def forward(self, image):
        if self.channels == 1:
            return image[:, :1] * self.gain
        return torch.cat([image[:, :2], image[:, :1]-10], dim=1) * self.gain


def configuration(task="unet"):
    return {"device": "cpu", "model": {"n_channels": 1} if task == "unet" else {"bsize": 32},
            "pipeline": {"type": task, "config": {"tile_bsize": 32}},
            "inference": {"tile_batch_size": 4}, "wandb": {"enabled": False}}


class PipelineContracts(unittest.TestCase):
    def test_catalog_is_lazy_and_has_only_two_builtins(self):
        code = "from src.models.registry import ModelRegistry as R; import sys; assert R.list_models()==['cellpose','unet']; assert R.list_pipelines()==['cellpose','unet']; assert 'torch' not in sys.modules; assert 'wandb' not in sys.modules; assert 'segment_anything' not in sys.modules; R.get_model_info('unet'); assert 'torch' not in sys.modules"
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in ("deeplab", "cellprob", "hiera", "mae_unet", "cellpose_specialist"):
            with self.assertRaises(ValueError):
                ModelRegistry.create_model(name, {})
        with self.assertRaises(ValueError):
            ModelRegistry.create_pipeline("w_cellpose", {})

    def test_classic_unet_constructs_and_forwards_without_optional_backbones(self):
        model = ModelRegistry.create_model("unet", {"architecture": "unet", "n_channels": 1, "n_classes": 1, "bilinear": True, "device": "cpu"})
        with torch.no_grad():
            output = model.eval()(torch.zeros(1,1,32,32))
        self.assertEqual(tuple(output.shape), (1,1,32,32))

    def test_both_task_classes_import_without_wandb_or_piq(self):
        with patch.dict(sys.modules, {"wandb": None, "piq": None}):
            for name in ("unet", "cellpose"):
                pipeline = ModelRegistry.create_pipeline(name, configuration(name))
                self.assertFalse(pipeline.tracker.enabled)

    def test_disabled_tracker_never_imports_wandb(self):
        with patch.dict(sys.modules, {"wandb": None}):
            tracker = ExperimentLogger({})
            tracker.start()
            tracker.log({"loss": 1})
            tracker.finish()
            self.assertIsNone(tracker.run)

    def test_csv_eval_and_standalone_preprocessing_agree(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for channels in (1,2,3,4):
                image = np.arange(19*23*channels, dtype=np.uint16).reshape(19,23,channels)
                image = image[...,0] if channels==1 else image
                tifffile.imwrite(root/"image.tif", image, photometric="minisblack")
                dataset = CSVDataset(pd.DataFrame({"image_path": [str(root/"image.tif")], "mask_path": [str(root/"mask.tif")]}),
                                     is_training=False, enable_cache=False, transform_config={"target_size": None})
                actual,_ = dataset._load_image(root/"image.tif")
                np.testing.assert_allclose(actual, preprocess_image(image))

    def test_unet_tiling_preserves_odd_small_image_and_batch_shapes(self):
        config=configuration()
        predictor=Predictor(PixelModel(),config)
        images=np.random.default_rng(4).random((2,3,17,29), dtype=np.float32)
        result=predictor.predict_tensor(images)
        self.assertEqual(result["prediction"].shape,(2,17,29,1))
        np.testing.assert_allclose(result["raw"][...,0],images[:,0],atol=1e-6)
        self.assertGreaterEqual(result["elapsed_seconds"],0)

    def test_cellpose_flow_postprocessing_contract(self):
        predictor=Predictor(PixelModel(3),configuration("cellpose"))
        with patch("src.models.cellpose.dynamics.resize_and_compute_masks", return_value=np.zeros((17,29),np.uint16)) as masks:
            result=predictor.predict_tensor(np.zeros((1,3,17,29),np.float32))
        self.assertEqual(result["prediction"].shape,(1,17,29))
        self.assertEqual(masks.call_args.args[0].shape,(2,17,29))
        np.testing.assert_allclose(masks.call_args.args[1],-10,atol=1e-5)

    def test_inference_loading_checks_weights_before_use(self):
        for checkpoint in ({"gain": torch.tensor([2.0])}, {"model_state_dict": {"gain": torch.tensor([2.0])}}, {"state_dict": {"module.gain": torch.tensor([2.0])}}):
            with patch.object(ModelRegistry,"create_model",return_value=PixelModel()):
                predictor=Predictor.from_checkpoint("unet",configuration(),checkpoint)
                self.assertEqual(predictor.model.gain.item(),2)
                self.assertFalse(predictor.model.training)
        with patch.object(ModelRegistry,"create_model",return_value=PixelModel()):
            with self.assertRaises(RuntimeError):
                Predictor.from_checkpoint("unet",configuration(),{"wrong": torch.ones(1)})

    def test_inference_checkpoint_file_loads_without_pretrained_download(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"model.pth"
            torch.save({"model_state_dict": {"gain": torch.tensor([3.0])}},path)
            with patch.object(ModelRegistry,"create_model",return_value=PixelModel()) as create:
                predictor=Predictor.from_checkpoint("unet",configuration(),path)
            self.assertEqual(predictor.model.gain.item(),3)
            self.assertIsNone(create.call_args.args[1]["pretrained_model"])

    def test_inference_does_not_construct_training_objects(self):
        with patch("src.pipeline.base_pipeline.BasePipeline.__init__",side_effect=AssertionError("training constructed")), \
             patch("src.dataloader.csv_data_manager.CSVDataManager.__init__",side_effect=AssertionError("training data constructed")):
            result=Predictor(PixelModel(),configuration()).predict_image(np.zeros((7,9),np.uint16))
        self.assertEqual(result["prediction"].shape,(1,7,9,1))

    def test_output_overwrite_is_rejected_and_uint32_ids_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"mask.tif"
            prediction=np.array([[0,70000]],np.uint32)
            Predictor.save_prediction(prediction,path)
            np.testing.assert_array_equal(tifffile.imread(path),prediction)
            with self.assertRaises(FileExistsError):
                Predictor.save_prediction(prediction,path)

    def test_cache_can_be_spawn_pickled_without_copying_images(self):
        cache=ThreadSafeLRUCache(maxsize=7,max_memory_mb=1)
        cache.put("sample",np.ones((3,4)))
        restored=pickle.loads(pickle.dumps(cache))
        self.assertEqual(restored.maxsize,7)
        self.assertIsNone(restored.get("sample"))
        restored.put("new",np.zeros((2,2)))
        self.assertIsNotNone(restored.get("new"))

    def test_csv_full_image_inference_does_not_change_validation_crop(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rows=[]
            for i,split in enumerate(("train","val","test")):
                image=np.ones((270+i,280+i),np.uint16)
                tifffile.imwrite(root/f"image{i}.tif",image)
                tifffile.imwrite(root/f"mask{i}.tif",image)
                rows.append({"image_path":str(root/f"image{i}.tif"),"mask_path":str(root/f"mask{i}.tif"),"split":split})
            pd.DataFrame(rows).to_csv(root/"data.csv",index=False)
            config={"seed":12,"data":{"type":"csv"},"csv":{"csv_path":str(root/"data.csv")},
                    "training":{"batch_size":2,"num_workers":0},"cache":{"enabled":False},
                    "transform":{"target_size":[256,256],"enable_augmentation":False}}
            manager=CSVDataManager(config)
            self.assertEqual(tuple(next(iter(manager.create_val_loader()))["image"].shape[-2:]),(256,256))
            manager.set_inference_mode()
            self.assertEqual(tuple(next(iter(manager.create_val_loader()))["image"].shape[-2:]),(271,281))
            self.assertEqual(manager.create_val_loader().batch_size,1)
            self.assertEqual(config["transform"]["target_size"],[256,256])

    def test_instance_metrics_reusable_without_pipeline_and_accept_paths(self):
        metrics=InstanceMetrics({"metrics":{"min_pixels":1}})
        gt=np.array([[1,1,0],[0,2,2]],np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"gt.tif"
            tifffile.imwrite(path,gt)
            metrics.update(path,path)
        self.assertEqual(metrics.compute()["pq"],1)
        self.assertNotIn("ap_50",metrics.compute())
        self.assertEqual(len(metrics.get_metrics()["pq"]),1)

    def test_inference_loader_outputs_and_records_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            batch={"image":torch.zeros(2,3,11,13),"image_path":["a.tif","b.tif"]}
            report=Predictor(PixelModel(),configuration()).predict_loader([batch],directory)
            self.assertEqual(report["samples"],2)
            self.assertEqual(tifffile.imread(Path(directory)/"a.tif").shape,(11,13))
            self.assertEqual(json.loads((Path(directory)/"metrics.json").read_text())["samples"],2)

    def test_csv_worker_spawn_reads_actual_sample_with_cache_enabled(self):
        from src.dataloader.csv_dataset import create_dataloader
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            tifffile.imwrite(root/"image.tif",np.ones((12,14),np.uint16))
            tifffile.imwrite(root/"mask.tif",np.ones((12,14),np.uint16))
            pd.DataFrame({"image_path":[str(root/"image.tif")],"mask_path":[str(root/"mask.tif")],"split":["val"]}).to_csv(root/"data.csv",index=False)
            loader=create_dataloader(root/"data.csv",split="val",is_training=False,num_workers=1,
                                     persistent_workers=False,batch_size=1,enable_cache=True,
                                     transform_config={"target_size":[16,16],"enable_augmentation":False})
            batches=list(loader)
            self.assertEqual(tuple(batches[0]["image"].shape),(1,3,16,16))

    def test_evaluator_uses_same_csv_samples_for_all_models(self):
        from evaluate import evaluate
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            gt=np.array([[1,1,0],[0,2,2]],np.uint16)
            tifffile.imwrite(root/"gt.tif",gt)
            for name in ("a","b"):
                (root/name).mkdir()
                tifffile.imwrite(root/name/"image.tif",gt)
            pd.DataFrame({"image_path":["image.tif"],"mask_path":["gt.tif"],"split":["test"]}).to_csv(root/"data.csv",index=False)
            report=evaluate(root/"data.csv",{"a":root/"a","b":root/"b"},root/"results",data_root=root,min_pixels=1)
            self.assertEqual(report["models"]["a"]["pq"],1)
            self.assertEqual(report["models"]["a"],report["models"]["b"])
            self.assertTrue((root/"results"/"samples.csv").is_file())
            (root/"b"/"image.tif").unlink()
            with self.assertRaises(FileNotFoundError):
                evaluate(root/"data.csv",{"a":root/"a","b":root/"b"},root/"other",data_root=root)

    def test_export_resolves_default_catalog_before_model_import(self):
        from export_onnx.transfer_to_onnx import infer_model_name_from_config, load_full_config
        path=Path(__file__).resolve().parents[1]/"src/models/unet/config.yaml"
        self.assertEqual(infer_model_name_from_config(path),"unet")
        config=load_full_config("unet",None)
        self.assertEqual(config["pipeline"]["type"],"unet")
        self.assertEqual(config["model"]["architecture"],"unet")

    def test_unet_model_weight_entry_rejects_incompatible_weights(self):
        from src.models.unet.model import UnetModel
        model=UnetModel.__new__(UnetModel)
        torch.nn.Module.__init__(model)
        model.model=PixelModel()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"weights.pth"
            torch.save({"state_dict":{"gain":torch.tensor([5.0])}},path)
            model.load_model(path)
            self.assertEqual(model.model.gain.item(),5)
            torch.save({"wrong":torch.ones(1)},path)
            with self.assertRaises(RuntimeError): model.load_model(path)
            self.assertEqual(model.model.gain.item(),5)

    def test_predict_cli_accepts_image_only_csv_and_real_checkpoint(self):
        import predict
        import yaml
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            tifffile.imwrite(root/"sample.tif",np.arange(99,dtype=np.uint16).reshape(9,11))
            pd.DataFrame({"image_path":["sample.tif"]}).to_csv(root/"input.csv",index=False)
            (root/"config.yaml").write_text(yaml.safe_dump(configuration()),encoding="utf-8")
            torch.save(PixelModel().state_dict(),root/"model.pth")
            argv=["predict.py","--model","unet","--config",str(root/"config.yaml"),"--set",f"experiment.output_dir={root / 'runs'}",
                  "--checkpoint",str(root/"model.pth"),"--csv",str(root/"input.csv"),
                  "--data-root",str(root),"--output-dir",str(root/"output")]
            with patch.object(sys,"argv",argv),patch.object(ModelRegistry,"create_model",return_value=PixelModel()):
                predict.main()
            self.assertEqual(tifffile.imread(root/"output/sample.tif").shape,(9,11))
            self.assertEqual(len(json.loads((root/"output/manifest.json").read_text())["samples"]),1)

    def test_model_defaults_load_model_section_only(self):
        from src.models.unet.model import UnetModel
        from src.models.cellpose.model import CellposeModel
        self.assertIn("architecture",UnetModel._load_config(None))
        self.assertIn("net_type",CellposeModel._load_config(None))
        self.assertNotIn("training",UnetModel._load_config(None))

    def test_binary_evaluation_works_without_wandb(self):
        from evaluate import evaluate
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"pred").mkdir()
            gt=np.array([[255,255],[0,0]],np.uint8)
            tifffile.imwrite(root/"gt.tif",gt)
            tifffile.imwrite(root/"image.tif",gt)
            tifffile.imwrite(root/"pred/image.tif",gt)
            pd.DataFrame({"image_path":["image.tif"],"mask_path":["gt.tif"],"split":["test"]}).to_csv(root/"data.csv",index=False)
            with patch.dict(sys.modules,{"wandb":None}):
                result=evaluate(root/"data.csv",{"model":root/"pred"},root/"report",data_root=root,mode="binary",plot_bad_cases=True,bad_case_threshold=1.1)
            self.assertEqual(result["models"]["model"]["dice"],1.0)
            self.assertTrue((root/"report/summary.png").is_file())
            self.assertTrue((root/"report/distribution_dice.png").is_file())
            self.assertTrue((root/"report/case_00000.png").is_file())

    def test_binary_counts_and_instance_boundaries_are_explicit(self):
        from src.evaluation.segmentation_metrics import SegMetricsTorch
        from src.visualization.group_visual import find_boundaries
        metrics=SegMetricsTorch(device="cpu")
        metrics.update(np.array([[1,1],[0,0]],np.uint8),np.array([[1,0],[1,0]],np.uint8))
        self.assertAlmostEqual(metrics.compute()["dice"],0.5)
        self.assertAlmostEqual(metrics.compute()["iou"],1/3)
        labels=np.array([[1,1,2],[1,1,2]])
        np.testing.assert_array_equal(find_boundaries(labels),[[False,True,True],[False,True,True]])

    def test_plot_runtime_does_not_import_torch(self):
        code="import sys; import numpy as np; import matplotlib; matplotlib.use('Agg'); from src.visualization import plot_model_summary, plot_score_distribution; import matplotlib.pyplot as plt; assert 'torch' not in sys.modules; f=plot_model_summary({'model':{'dice':1.0}}); assert hasattr(f,'savefig'); plt.close(f); figures=plot_score_distribution({'model':{'dice':[1.0]}}); assert figures; [plt.close(f) for f in figures.values()]"
        result=subprocess.run([sys.executable,"-B","-c",code],capture_output=True,encoding="utf-8",timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__ == "__main__":
    unittest.main()
