"""Train a model using code defaults < experiment YAML < explicit CLI overrides."""
import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time
from src.models.registry import ModelRegistry
from src.utils.config import (MISSING, add_set_argument, code_defaults, merge_configs,
    model_settings, parse_overrides, read_experiment, resolve_config)
from src.utils.run_record import create_run, finish_run, write_record

DEFAULT_TRAINING_EPOCHS = 100
DEFAULT_SEED = 1314
DEFAULT_INFERENCE_DATASETS = ["train", "val", "test"]


def load_model_config(model_name):
    """Compatibility API: return stable Python defaults, never read model YAML."""
    return code_defaults(model_name)


def setup_logging(config, model_name):
    directory = Path(config["logging"]["log_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=getattr(logging, config["logging"]["level"]),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(directory/"training.log", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)], force=True)
    return logging.getLogger(f"{model_name}_trainer")


def train_single_model(model_name, base_config=None, output_dir=None, data_dir=None,
        force_config=False, epochs=None, learning_rate=None, batch_size=None, device=None,
        inference_datasets=None, early_stopping=None, patience=None, min_delta=None,
        monitor_metric=None, seed=None, checkpoint_save_dir=None, save_frequency=None,
        checkpoint_monitor=None, resume=None, *, set_values=None, config_path=None,
        encoder_lr=None, decoder_lr=None, command=None):
    pipeline = None
    run_dir = None
    try:
        named = {key: value for key, value in {
            "experiment.output_dir": str(output_dir) if output_dir is not None else None,
            "csv.data_root": data_dir, "training.epochs": epochs,
            "training.optimizer.lr": learning_rate, "training.batch_size": batch_size,
            "device": device, "early_stopping.enabled": early_stopping,
            "early_stopping.patience": patience, "early_stopping.min_delta": min_delta,
            "early_stopping.monitor": monitor_metric, "seed": seed,
            "checkpoint.save_dir": checkpoint_save_dir, "checkpoint.save_frequency": save_frequency,
            "checkpoint.monitor": checkpoint_monitor,
            "training.optimizer.differential_lr.encoder": encoder_lr,
            "training.optimizer.differential_lr.decoder": decoder_lr,
        }.items() if value is not None}
        if inference_datasets is not None:
            for split in ("train", "val", "test"):
                named[f"inference.datasets.{split}"] = split in inference_datasets
        if resume is not None:
            named.update({f"checkpoint.load_checkpoint.{key}":value for key,value in
                dict(enabled=True,path=resume,load_weight=True,load_optimizer=True,
                     load_lr_scheduler=True,resume_epoch=True).items()})
        overrides = parse_overrides(set_values, named)
        config = resolve_config(model_name, base_config if config_path is None else None,
                                config_path=config_path, overrides=overrides, mode="train")
        run_dir = create_run(config,"train",command)
        logger = setup_logging(config,model_name)
        if force_config:
            logger.warning("--force_config is deprecated; precedence is always defaults < YAML < CLI")
        logger.info("Run directory: %s",run_dir)
        logger.info("Resolved device=%s, seed=%s, csv=%s, batch=%s, epochs=%s, scheduler_max_epochs=%s",
            config["device"],config["seed"],config["csv"]["csv_path"],config["training"]["batch_size"],
            config["training"]["epochs"],config["lr_scheduler"]["config"]["max_epochs"])
        pipeline = ModelRegistry.create_pipeline(config["pipeline"]["type"],config)
        pipeline.run_dir = run_dir
        model = ModelRegistry.create_model(model_name,model_settings(config))
        pipeline.setup_model(model)
        start = time.perf_counter()
        results = pipeline.train(config)
        report = {"model_name":model_name,"run_dir":str(run_dir),"training_time":time.perf_counter()-start,
                  "config":config,"results":results,"timestamp":time.strftime("%Y-%m-%d %H:%M:%S")}
        write_record(run_dir,"training_results.json",report)
        finish_run(run_dir)
        return report
    except Exception as error:
        logging.exception("Training failed for %s",model_name)
        if run_dir is not None:
            finish_run(run_dir,error)
        return {"model_name":model_name,"error":str(error),"success":False,
                "run_dir":str(run_dir) if run_dir else None}
    finally:
        if pipeline is not None and hasattr(pipeline,"tracker"):
            pipeline.tracker.finish()
        if run_dir is not None:
            for handler in list(logging.getLogger().handlers):
                if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename).parent == Path(config['logging']['log_dir']):
                    logging.getLogger().removeHandler(handler)
                    handler.close()


def create_simple_summary(results, output_dir):
    directory = Path(output_dir)
    directory.mkdir(parents=True,exist_ok=True)
    (directory/"training_summary.json").write_text(json.dumps(results,ensure_ascii=False,indent=2,default=str),encoding="utf-8")


def list_available_models():
    names=ModelRegistry.list_models()
    print("Available models: " + ", ".join(names))
    return names


def setup_cuda_deterministic():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")


def build_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model","--models",dest="models",nargs="+",default=None)
    parser.add_argument("--list-models",action="store_true")
    parser.add_argument("--config",help="One experiment YAML; no implicit model YAML")
    for name,kind in [("data_dir",str),("output_dir",str),("epochs",int),("learning_rate",float),
                      ("encoder_lr",float),("decoder_lr",float),("batch_size",int),("device",str),
                      ("patience",int),("min_delta",float),("monitor_metric",str),("seed",int),
                      ("checkpoint_save_dir",str),("save_frequency",int),("checkpoint_monitor",str),("resume",str)]:
        flags=["--"+name]
        if "_" in name:
            flags.append("--"+name.replace("_","-"))
        parser.add_argument(*flags,dest=name,type=kind,default=None)
    parser.add_argument("--early-stopping",action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument("--inference_datasets","--inference-datasets",nargs="*",choices=["train","val","test"],default=None)
    parser.add_argument("--force_config",action="store_true",help="Deprecated compatibility flag")
    parser.add_argument("--summary",action="store_true")
    add_set_argument(parser)
    return parser


def main():
    setup_cuda_deterministic()
    parser=build_parser()
    args=parser.parse_args()
    if args.list_models:
        list_available_models()
        return
    supplied=read_experiment(args.config)
    models=args.models or [supplied.get("model",{}).get("name","cellpose")]
    results=[]
    for model_name in models:
        result=train_single_model(model_name,config_path=args.config,output_dir=args.output_dir,
            data_dir=args.data_dir,force_config=args.force_config,epochs=args.epochs,
            learning_rate=args.learning_rate,batch_size=args.batch_size,device=args.device,
            inference_datasets=args.inference_datasets,early_stopping=args.early_stopping,
            patience=args.patience,min_delta=args.min_delta,monitor_metric=args.monitor_metric,
            seed=args.seed,checkpoint_save_dir=args.checkpoint_save_dir,save_frequency=args.save_frequency,
            checkpoint_monitor=args.checkpoint_monitor,resume=args.resume,set_values=args.set,
            encoder_lr=args.encoder_lr,decoder_lr=args.decoder_lr)
        results.append(result)
    if args.summary:
        for result in results:
            if result.get("run_dir"):
                create_simple_summary(results,result["run_dir"])
    if any("error" in result for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
