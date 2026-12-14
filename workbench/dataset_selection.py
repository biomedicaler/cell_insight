"""CSV inspection in a bounded helper, without image loading or DataLoaders."""
import base64
import csv
import io
import os
from pathlib import Path
from types import SimpleNamespace

from .input_files import digest, local_path, observe_sample, read_file

MANIFEST_BYTES = 4 * 1024 * 1024
MAX_ROWS = 10000


def inspect_datasets(config, *, allowed_roots=(), max_rows=MAX_ROWS):
    import pandas as pd
    from .settings import require_input_root

    options = config["csv"]
    errors, warnings, manifests, frames = [], [], [], []
    if options["label_type"] not in {"mask", "flow", "flow_labels"}:
        errors.append({"code": "LABEL_TYPE_UNSUPPORTED", "path": "/csv/label_type"})
    if config["model"]["name"] == "cellpose" and options["label_type"] not in {"flow", "flow_labels"}:
        errors.append({"code": "CELLPOSE_FLOW_REQUIRED", "path": "/csv/label_type"})
    root = local_path(options["data_root"])
    if not root.is_dir():
        raise ValueError("Dataset root does not exist")
    context = {key: options[key] for key in ("data_root", "image_key", "target_key", "weight_key", "label_type", "filter_config", "repeat", "mix_ratio")}
    context["data_root"] = str(root)
    paths = [("primary", options["csv_path"])]
    if options["secondary_csv"]:
        paths.append(("secondary", options["secondary_csv"]))
    all_images = set()
    train_images = set()
    for role, source in paths:
        evidence, raw = read_file(source, limit=MANIFEST_BYTES, retain=True)
        # pandas otherwise mangles duplicate headers, concealing ambiguity.
        header = next(csv.reader(io.StringIO(raw.decode("utf-8-sig"))), [])
        if len(header) != len(set(header)):
            raise ValueError("Duplicate CSV columns")
        frame = pd.read_csv(io.BytesIO(raw), nrows=max_rows + 1)
        if len(frame) > max_rows:
            raise ValueError("Manifest exceeds the supported row limit")
        required = {"split", options["image_key"], options["target_key"]}
        missing = required - set(frame.columns)
        unknown = set(options["filter_config"]) - set(frame.columns)
        if missing or unknown:
            errors.append({"code": "CSV_COLUMNS_INVALID", "role": role,
                           "missing": sorted(missing), "unknown_filters": sorted(unknown)})
            continue
        if options["image_key"] == "image_path":
            # Existing utility only knows the conventional image column. It
            # does not validate split/targets/custom mappings by itself.
            from tools.validate_dataset import validate_csv_structure
            if not validate_csv_structure(frame)[0]:
                errors.append({"code": "CSV_EMPTY", "role": role})
        filtered = frame
        for column, value in options["filter_config"].items():
            filtered = filtered[filtered[column].isin(value)] if isinstance(value, list) else filtered[filtered[column] == value]
        splits = {split: int((filtered["split"] == split).sum()) for split in ("train", "val", "test")}
        if splits["train"] == 0:
            errors.append({"code": "EMPTY_TRAIN", "role": role})
        if role == "primary" and splits["val"] == 0:
            warnings.append({"code": "EMPTY_VAL", "message": "The existing Pipeline skips validation for an empty validation set."})
        if not filtered["split"].isin(["train", "val", "test"]).all():
            warnings.append({"code": "IGNORED_SPLIT", "role": role})
        used = filtered[filtered["split"].isin(["train"] if role == "secondary" else ["train", "val", "test"])]
        version = digest({"manifest": evidence, "context": context, "role": role})
        samples, identities, unique = [], [], set()
        for index, row in used.iterrows():
            try:
                for column in (options['image_key'], options['target_key'], 'cellprob_mask_path'):
                    if column in row and not pd.isna(row[column]):
                        require_input_root(row[column], allowed_roots, root)
                image = observe_sample(row[options["image_key"]], root)
                target = observe_sample(row[options["target_key"]], root)
                extras = []
                # mask_path is metadata only when it is not the selected
                # target; cellprob_mask_path is actually decoded by __getitem__.
                for column in ("cellprob_mask_path",):
                    if column in row and column != options["target_key"] and not pd.isna(row[column]):
                        extras.append(observe_sample(row[column], root))
                key = os.path.normcase(image["path"])
                unique.add(key)
                all_images.add(key)
                if row["split"] == "train":
                    train_images.add(key)
                identities.append([int(index), image, target, extras])
                if len(samples) < 20:
                    samples.append({"sample_id": digest([version, int(index)]), "row_index": int(index),
                                    "split": str(row["split"]), "image_path": image["path"], "target_path": target["path"]})
            except (OSError, ValueError, TypeError):
                if len(errors) < 50:
                    errors.append({"code": "SAMPLE_PATH_UNREADABLE", "role": role, "row_index": int(index)})
        manifests.append({**evidence, "role": role, "version_fingerprint": version,
            "bytes_base64": base64.b64encode(raw).decode("ascii"), "context": context,
            "csv_rows": len(frame), "filtered_rows": len(filtered), "used_rows": len(used),
            "unique_images": len(unique), "split_rows": splits, "sample_preview": samples,
            "sample_identity_digest": digest(identities), "sample_observation_scope": "paths_size_mtime_identity_readability"})
        frames.append(filtered[filtered["split"] == "train"])
    if errors:
        estimate = None
    elif len(frames) == 2:
        estimate = int(len(frames[0]) * options["repeat"] * (1 + options["mix_ratio"]))
        if config["training"]["epoch_samples"] is not None:
            warnings.append({"code": "EPOCH_SAMPLES_UNUSED"})
    else:
        train = frames[0]
        if "cell_type" in train and options["weight_key"] in train:
            if train["cell_type"].isna().any():
                errors.append({"code": "MISSING_CELL_TYPE", "role": "primary"})
                estimate = None
            else:
                # Reuse the real sampler's count without constructing a model,
                # iterating a sampler or reading any image tensor.
                from src.dataloader.csv_dataset import SubsamplingEpochSampler
                dataset = SimpleNamespace(df=train.reset_index(drop=True), repeat=options["repeat"], weight_key=options["weight_key"])
                estimate = len(SubsamplingEpochSampler(dataset, epoch_samples=config["training"]["epoch_samples"], seed=config["seed"]))
        else:
            estimate = len(train) * options["repeat"]
            if config["training"]["epoch_samples"] is not None:
                warnings.append({"code": "EPOCH_SAMPLES_UNUSED"})
    return {"errors": errors, "warnings": warnings, "manifests": manifests,
            "unique_images": len(all_images), "unique_train_images": len(train_images),
            "estimated_samples_per_epoch": estimate, "actual_samples_observed": None,
            "sampling_scope": "count_only_no_iteration", "context": context}
