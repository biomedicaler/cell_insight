"""CSV-driven evaluation of saved predictions on the same fixed sample set."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from src.evaluation.instance_metrics import InstanceMetrics
from src.training.experiment_logger import ExperimentLogger


def evaluate(csv_path, prediction_dirs, output_dir, *, split="test", data_root=None,
             mode="instance", threshold=0.5, iou_threshold=0.5, min_pixels=10,
             plot_bad_cases=False, bad_case_threshold=0.7, max_plots=50):
    frame = pd.read_csv(csv_path)
    required = {"image_path", "mask_path", "split"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Evaluation CSV requires columns: {sorted(required)}")
    frame = frame[frame["split"] == split].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"No samples in split {split!r}")
    if not prediction_dirs:
        raise ValueError("At least one prediction directory is required")
    root = Path(data_root or ".")
    images = [(root / value).resolve() for value in frame["image_path"]]
    masks = [(root / value).resolve() for value in frame["mask_path"]]
    names = [path.stem + ".tif" for path in images]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate image basenames would make prediction matching ambiguous")
    predictions = {name: [(Path(directory)/filename).resolve() for filename in names] for name,directory in prediction_dirs.items()}
    missing = [str(path) for path in masks + [p for paths in predictions.values() for p in paths] if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing GT/predictions; comparison aborted: {missing[:5]}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output/"metrics.json").exists() or (output/"samples.csv").exists():
        raise FileExistsError("Evaluation output exists; choose a new output directory")
    results, records = {}, []
    for name, paths in predictions.items():
        if mode == "instance":
            metrics = InstanceMetrics({"metrics":{"min_pixels":min_pixels,"iou_threshold":iou_threshold}})
        elif mode == "binary":
            from src.evaluation.segmentation_metrics import SegMetricsTorch
            metrics = SegMetricsTorch(device="cpu", threshold=threshold)
        else:
            raise ValueError("mode must be instance or binary")
        for i, (prediction, target) in enumerate(zip(paths, masks)):
            before = {key: len(values) for key, values in metrics.get_metrics().items()}
            metrics.update(prediction, target)
            values = {key: float(items[-1]) for key,items in metrics.get_metrics().items() if len(items)>before.get(key,0)}
            records.append({"model":name, "image_path":str(images[i]), "mask_path":str(target),
                            "prediction_path":str(prediction), "included":bool(values), **values})
        results[name] = metrics.compute()
    report = {"mode":mode, "split":split, "csv":str(Path(csv_path).resolve()), "samples":len(frame),
              "iou_threshold":iou_threshold, "min_pixels":min_pixels, "threshold":threshold,
              "aggregation":"instance: micro plus macro mean/std; binary: micro", "models":results}
    (output/"metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),encoding="utf-8")
    pd.DataFrame(records).to_csv(output/"samples.csv",index=False)
    if plot_bad_cases:
        # Keep plotting in a process without PyTorch: separate OpenMP runtimes.
        subprocess.run([sys.executable, "-B", "-m", "src.visualization.render",
                        str(output.resolve()), "--bad-case-threshold", str(bad_case_threshold),
                        "--max-plots", str(max_plots)], check=True, cwd=Path(__file__).resolve().parent)
    return report


def build_parser():
    from src.utils.config import add_set_argument
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=["cellpose","unet"])
    parser.add_argument("--config")
    parser.add_argument("--csv")
    parser.add_argument("--prediction-dir",action="append",metavar="NAME=DIR")
    parser.add_argument("--output-dir")
    parser.add_argument("--data-root")
    parser.add_argument("--split",choices=["train","val","test"])
    parser.add_argument("--mode",choices=["instance","binary"])
    parser.add_argument("--threshold",type=float)
    parser.add_argument("--iou-threshold",type=float)
    parser.add_argument("--min-pixels",type=int)
    parser.add_argument("--plot-bad-cases",action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument("--wandb",action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument("--wandb-project")
    add_set_argument(parser)
    return parser


def main():
    from src.utils.config import parse_overrides,read_experiment,resolve_config
    from src.utils.run_record import create_run,finish_run
    args=build_parser().parse_args()
    supplied=read_experiment(args.config)
    name=args.model or supplied.get("model",{}).get("name","cellpose")
    named={p:v for p,v in {"evaluation.csv_path":args.csv,"evaluation.output_dir":args.output_dir,
        "csv.data_root":args.data_root,"evaluation.split":args.split,"evaluation.mode":args.mode,
        "evaluation.threshold":args.threshold,"evaluation.iou_threshold":args.iou_threshold,
        "evaluation.min_pixels":args.min_pixels,"evaluation.plot_bad_cases":args.plot_bad_cases,
        "wandb.enabled":args.wandb,"wandb.project":args.wandb_project}.items() if v is not None}
    if args.prediction_dir is not None:
        directories={}
        for item in args.prediction_dir:
            key,sep,directory=item.partition("=")
            if not sep or not key or not directory or key in directories:
                raise ValueError("--prediction-dir requires unique NAME=DIR entries")
            directories[key]=directory
        named["evaluation.prediction_dirs"]=directories
    config=resolve_config(name,config_path=args.config,overrides=parse_overrides(args.set,named),mode="evaluate")
    settings=config["evaluation"]
    if not settings["csv_path"] or not settings["prediction_dirs"]:
        raise ValueError("Evaluation requires evaluation.csv_path and evaluation.prediction_dirs")
    run_dir=create_run(config,"evaluate")
    tracker=ExperimentLogger(config)
    try:
        report=evaluate(settings["csv_path"],settings["prediction_dirs"],settings["output_dir"],
            data_root=config["csv"]["data_root"],**{k:settings[k] for k in
                ("split","mode","threshold","iou_threshold","min_pixels","plot_bad_cases","bad_case_threshold","max_plots")})
        tracker.start(mode="inference")
        tracker.log({f"{model}/{metric}":value for model,values in report["models"].items() for metric,value in values.items()})
        finish_run(run_dir)
        print(f"Evaluated {report['samples']} samples; run record: {run_dir}")
    except Exception as error:
        finish_run(run_dir,error)
        raise
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
