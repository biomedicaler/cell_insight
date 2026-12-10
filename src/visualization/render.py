"""Render saved evaluation artifacts in a process that never imports torch."""
import argparse
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .group_visual import SegmentationComparator, plot_model_summary, plot_score_distribution


def render(output_dir, bad_case_threshold=0.7, max_plots=50):
    output=Path(output_dir)
    report=json.loads((output/"metrics.json").read_text(encoding="utf-8"))
    samples=pd.read_csv(output/"samples.csv")
    mode=report["mode"]
    primary="pq" if mode=="instance" else "dice"
    comparator=SegmentationComparator(mode=mode, iou_threshold=report["iou_threshold"], threshold=report["threshold"])
    metadata={"model","image_path","mask_path","prediction_path","included"}
    metric_columns=[key for key in samples.columns if key not in metadata]
    plotted=0
    for index,(image_path, group) in enumerate(samples.groupby("image_path",sort=False)):
        if primary not in group or not (group[primary]<bad_case_threshold).any():
            continue
        if plotted>=max_plots: break
        if not Path(image_path).is_file(): raise FileNotFoundError(image_path)
        data={"input":image_path,"mask":group.iloc[0]["mask_path"],"predictions":{}}
        for _,row in group.iterrows():
            data["predictions"][row["model"]]={"pred":row["prediction_path"],
                "metrics":{key:float(row[key]) for key in metric_columns if pd.notna(row[key])}}
        destination=output/f"case_{index:05d}.png"
        comparator.plot_detailed_comparison(data,output_mode="save",save_path=str(destination))
        if not destination.is_file(): raise RuntimeError(f"Plot was not saved: {destination}")
        plotted+=1
    # Plot primary metrics only; *_mean/std remain in metrics.json for inspection.
    summary={model:{key:value for key,value in metrics.items() if not key.endswith(("_mean","_std"))}
             for model,metrics in report["models"].items()}
    figure=plot_model_summary(summary)
    if figure is not None:
        figure.savefig(output/"summary.png",bbox_inches="tight")
        plt.close(figure)
    distributions={model:{key:group[key].dropna().tolist() for key in metric_columns}
                   for model,group in samples.groupby("model",sort=False)}
    for name,figure in plot_score_distribution(distributions).items():
        figure.savefig(output/f"distribution_{name}.png",bbox_inches="tight")
        plt.close(figure)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir")
    parser.add_argument("--bad-case-threshold",type=float,default=0.7)
    parser.add_argument("--max-plots",type=int,default=50)
    args=parser.parse_args()
    render(args.output_dir,args.bad_case_threshold,args.max_plots)
