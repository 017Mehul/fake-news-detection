"""Score the exact shipped browser export on a dated publisher holdout, without retraining."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import pandas as pd

from benchmark_holdout import strict_holdout

BASE = Path(__file__).resolve().parent
BROWSER = BASE / "web"


def score_holdout(csv_path: Path, cutoff: str, publishers: list[str]) -> dict:
    dataset_bytes = csv_path.read_bytes()
    from io import BytesIO
    train, test, duplicates, excluded = strict_holdout(
        pd.read_csv(BytesIO(dataset_bytes)), cutoff, publishers
    )
    try:
        result = subprocess.run(
            ["node", str(BROWSER / "score-export.cjs")],
            input="".join(json.dumps(text) + "\n" for text in test["text"]),
            capture_output=True, check=True, encoding="utf-8",
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise ValueError("Could not run the local browser scorer; verify Node and the model integrity file.") from error
    manifest, *predictions = map(json.loads, result.stdout.splitlines())
    if len(predictions) != len(test) or any(p not in (0, 1, None) for p in predictions):
        raise ValueError("Browser scorer did not return exactly one valid result per article.")
    counts = {name: dict(real=0, fake=0, inconclusive=0) for name in ("real", "fake")}
    for expected, actual in zip(test["label"], predictions):
        name = "fake" if expected == 1 else "real"
        outcome = "inconclusive" if actual is None else "fake" if actual == 1 else "real"
        counts[name][outcome] += 1
    totals = {k: sum(v.values()) for k, v in counts.items()}
    covered = len(test) - sum(row["inconclusive"] for row in counts.values())
    correct = sum(counts[name][name] for name in counts)
    return {
        "protocol": "shipped_browser_model_publisher_time_holdout_no_retraining",
        "browser_model_sha256": manifest["sha256"],
        "browser_script_sha256": sha256((BROWSER / "script.js").read_bytes()).hexdigest(),
        "browser_policy_sha256": sha256((BROWSER / "decision.js").read_bytes()).hexdigest(),
        "dataset_sha256": sha256(dataset_bytes).hexdigest(),
        "cutoff_utc": cutoff,
        "reference_rows": len(train),
        "test_rows": len(test),
        "test_publishers": int(test["publisher"].nunique()),
        "duplicates_or_conflicts_removed": duplicates,
        "partition_exclusions": excluded,
        "counts_by_dataset_label": counts,
        "decision_coverage": covered / len(test),
        "coverage_by_dataset_label": {
            name: 1 - counts[name]["inconclusive"] / count for name, count in totals.items()
        },
        "accuracy_among_decided": correct / covered if covered else None,
        "correct_fraction_of_all_rows": correct / len(test),
        "limitation": (
            "Partition disjointness applies to supplied reference rows only; separately "
            "verify exact training provenance and near-duplicates. Dataset labeling "
            "is not independent fact-checking. Synthetic inputs are smoke tests only."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--cutoff", required=True)
    parser.add_argument("--holdout-publisher", action="append", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = json.dumps(score_holdout(args.csv, args.cutoff, args.holdout_publisher), indent=2) + "\n"
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
