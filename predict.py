"""Batch inference: code defaults < experiment YAML < explicit CLI."""
import argparse
import csv
from pathlib import Path
from time import perf_counter
from src.models.registry import ModelRegistry
from src.dataloader.preprocessing import read_image
from src.inference.predictor import Predictor
from src.utils.config import add_set_argument, model_settings, parse_overrides, read_experiment, resolve_config
from src.utils.run_record import create_run, finish_run, write_record


def build_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=ModelRegistry.list_models())
    parser.add_argument("--config")
    parser.add_argument("--checkpoint")
    source=parser.add_mutually_exclusive_group()
    source.add_argument("--images",nargs="+")
    source.add_argument("--csv")
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--device")
    add_set_argument(parser)
    return parser


def main():
    args=build_parser().parse_args()
    supplied=read_experiment(args.config)
    name=args.model or supplied.get("model",{}).get("name","cellpose")
    named={p:v for p,v in {"inference.checkpoint_path":args.checkpoint,
        "inference.images":args.images,"inference.csv_path":args.csv,"csv.data_root":args.data_root,
        "inference.output_dir":args.output_dir,"device":args.device}.items() if v is not None}
    if args.images is not None:
        named["inference.csv_path"]=None
    if args.csv is not None:
        named["inference.images"]=[]
    config=resolve_config(name,config_path=args.config,overrides=parse_overrides(args.set,named),mode="predict")
    settings=config["inference"]
    if not settings["checkpoint_path"]:
        raise ValueError("Inference requires inference.checkpoint_path or --checkpoint")
    if bool(settings["images"]) == bool(settings["csv_path"]):
        raise ValueError("Provide exactly one of inference.images / inference.csv_path")
    if settings["ensemble"]["enabled"]:
        raise ValueError("Standalone inference does not load auxiliary models; use the Pipeline inference API")
    if settings["csv_path"]:
        with open(settings["csv_path"],newline="",encoding="utf-8-sig") as stream:
            rows=csv.DictReader(stream)
            key=config["csv"]["image_key"]
            if key not in (rows.fieldnames or []):
                raise ValueError(f"Inference CSV requires {key}")
            images=[Path(config["csv"]["data_root"])/row[key] for row in rows]
    else:
        images=[Path(p) for p in settings["images"]]
    if not images or any(not p.is_file() for p in images):
        raise ValueError("Input images must be a nonempty list of existing files")
    names=[p.stem+".tif" for p in images]
    if len(names)!=len(set(names)):
        raise ValueError("Input basenames collide; use unique names")
    run_dir=create_run(config,"predict")
    try:
        output=Path(settings["output_dir"])
        if any((output/n).exists() for n in names) or (output/"manifest.json").exists():
            raise FileExistsError("Output already exists; choose a new directory")
        predictor=Predictor.from_checkpoint(name,config,settings["checkpoint_path"])
        output.mkdir(parents=True,exist_ok=True)
        records=[]
        start=perf_counter()
        for path,filename in zip(images,names):
            result=predictor.predict_image(read_image(path))
            if settings["save_results"]:
                predictor.save_prediction(result["prediction"][0],output/filename)
            records.append({"image":str(path.resolve()),"output":filename if settings["save_results"] else None,"inference_seconds":result["elapsed_seconds"]})
        write_record(output,"manifest.json",{"model":name,"checkpoint":settings["checkpoint_path"],
            "run_dir":str(run_dir),"config":config,"elapsed_seconds":perf_counter()-start,"samples":records})
        finish_run(run_dir)
        print(f"Saved {len(records)} predictions to {output}; run record: {run_dir}")
    except Exception as error:
        finish_run(run_dir,error)
        raise


if __name__ == "__main__":
    main()
