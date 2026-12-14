"""Regenerate UI fixtures from the actual Python Schema exporter; no training."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workbench.configuration.schema import export_schema


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Fail if committed fixtures differ from Python export')
    args = parser.parse_args()
    destination = ROOT / "frontend/src/test/fixtures"
    destination.mkdir(parents=True, exist_ok=True)
    for model in ("unet", "cellpose"):
        schema = export_schema(model, "train", pipeline_revision="component-fixture-only")
        path = destination / f"{model}-schema.json"
        text = json.dumps(schema, ensure_ascii=False, indent=2) + "\n"
        if args.check:
            if not path.exists() or path.read_text(encoding='utf-8') != text:
                raise SystemExit(f'Schema fixture drift: {model}; regenerate from Python')
        else:
            path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
