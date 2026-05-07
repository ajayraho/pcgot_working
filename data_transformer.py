import argparse
from pathlib import Path

from schema import standardize_paths, save_jsonl

# =========================
# CONFIG (optional defaults)
# =========================

DEFAULT_INPUT = ["data/raw/FOLIO/data/v0.0"]
DEFAULT_OUTPUT = "data/processed/folio/standardized.jsonl"
DEFAULT_DATASET = "folio"


def main(input_paths, output_path, dataset):
    print(f"[INFO] Dataset: {dataset}")
    print(f"[INFO] Loading from: {input_paths}")

    examples = standardize_paths(input_paths, dataset)

    print(f"[INFO] Processed {len(examples)} examples")

    save_jsonl(examples, output_path)

    print(f"[INFO] Saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", nargs="+", help="Input file(s) or folder(s)")
    parser.add_argument("--output", help="Output JSONL path")
    parser.add_argument("--dataset", help="Dataset name")

    args = parser.parse_args()

    input_paths = args.input if args.input else DEFAULT_INPUT
    output_path = args.output if args.output else DEFAULT_OUTPUT
    dataset = args.dataset if args.dataset else DEFAULT_DATASET

    main(input_paths, output_path, dataset)