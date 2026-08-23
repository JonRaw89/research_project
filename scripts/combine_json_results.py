import argparse
import json
import re
from pathlib import Path

FILENAME_PATTERN = re.compile(r"^c(?P<condition>\d+)_s(?P<seed>\d+)_job(?P<job>\d+)\.json$")


def parse_filename(path: Path):
    match = FILENAME_PATTERN.match(path.name)
    
    if not match:
        return {
            "source_filename": path.name,
            "condition_from_filename": None,
            "seed_from_filename": None,
            "job_id_from_filename": None,
        }

    return {
        "source_filename": path.name,
        "condition_from_filename": int(match.group("condition")),
        "seed_from_filename": int(match.group("seed")),
        "job_id_from_filename": match.group("job"),
    }


def combine_json_files(input_dir: Path, output_file: Path, expected_count: int | None = None):
    input_dir = input_dir.expanduser().resolve()
    output_file = output_file.expanduser().resolve()

    json_paths = sorted(input_dir.glob("*.json"))
    combined = []

    for path in json_paths:
        with path.open("r", encoding="utf-8") as f:
            content = json.load(f)

        metadata = parse_filename(path)
        if isinstance(content, dict):
            record = {
                "metadata": metadata,
                "data": content,
            }
        else:
            record = {
                "metadata": metadata,
                "data": content,
            }

        combined.append(record)

    if expected_count is not None and len(combined) != expected_count:
        raise ValueError(
            f"Expected {expected_count} JSON files, but found {len(combined)} in {input_dir}."
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    return combined


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-file", type=Path, default=Path("results/combined_results.json"))
    parser.add_argument("--expected-count", type=int, default=21 )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    combined = combine_json_files(args.input_dir, args.output_file, args.expected_count)
