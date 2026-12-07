"""Benchmark on later articles from entirely unseen publishers, without replacing saved artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from fake_news_detection import build_models


def parse_date(value):
    return pd.to_datetime(value, format="%Y-%m-%d", exact=True, utc=True, errors="coerce")


def strict_holdout(frame, cutoff, heldout_publishers):
    fields = {"text", "publisher", "date", "label"}
    if not fields.issubset(frame.columns):
        raise ValueError("CSV requires text, publisher, date (YYYY-MM-DD), and label (0 or 1).")
    date_regex = re.compile(r"\d{4}-\d{2}-\d{2}\Z", flags=re.ASCII)
    if not date_regex.fullmatch(cutoff) or pd.isna(cut_date := parse_date(cutoff)):
        raise ValueError("Cutoff must be a valid YYYY-MM-DD date.")
    frame = frame.copy()
    frame["text"] = frame["text"].fillna("").astype(str).str.strip()
    frame["publisher"] = frame["publisher"].fillna("").astype(str).str.strip().str.casefold()
    frame["date"] = frame["date"].fillna("").astype(str).map(
        lambda value: parse_date(value) if date_regex.fullmatch(value) else pd.NaT
    )
    frame["label"] = pd.to_numeric(frame["label"], errors="coerce")
    if frame["text"].eq("").any() or frame["publisher"].eq("").any() or frame["date"].isna().any():
        raise ValueError("Each article needs non-empty text, a publisher, and a valid ISO date.")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Labels must be 0 (dataset real) or 1 (dataset fake).")
    heldout = {name.strip().casefold() for name in heldout_publishers if name.strip()}
    if not heldout or heldout.difference(frame["publisher"]):
        raise ValueError("Supply known publisher names explicitly for the holdout.")
    # Remove every conflicting copy and retain only the earliest non-conflicting copy.
    # This compares normalized exact text, not paraphrases or near-duplicates.
    frame["text_key"] = frame["text"].str.casefold().str.replace(r"\s+", " ", regex=True)
    label_count = frame.groupby("text_key")["label"].transform("nunique")
    cleaned = frame[label_count.eq(1)].sort_values(
        ["date", "publisher"], kind="stable"
    ).drop_duplicates("text_key")
    unseen = cleaned["publisher"].isin(heldout)
    train = cleaned[~unseen & cleaned["date"].lt(cut_date)]
    test = cleaned[unseen & cleaned["date"].ge(cut_date)]
    for name, part in (("training", train), ("test", test)):
        if set(part["label"]) != {0, 1} or part["label"].value_counts().min() < 2:
            raise ValueError(f"The {name} partition needs at least two clean examples in each class.")
    return train, test, len(frame) - len(cleaned), len(cleaned) - len(train) - len(test)


def evaluate(frame, cutoff, heldout_publishers):
    train, test, removed, excluded = strict_holdout(frame, cutoff, heldout_publishers)
    metrics = {
        "protocol": "publisher_and_time_holdout",
        "cutoff_utc": cutoff,
        "train": {"articles": len(train), "publishers": sorted(set(train["publisher"]))},
        "test": {"articles": len(test), "publishers": sorted(set(test["publisher"]))},
        "exact_copies_or_conflicts_removed": removed,
        "nonmatching_articles_excluded": excluded,
        "models": {},
        "limitation": "Not a fact-check. No near-duplicate or paraphrase detection.",
    }
    for name, model in zip(("naive_bayes", "logistic_regression"), build_models()):
        model.fit(train["text"], train["label"])
        predicted = model.predict(test["text"])
        metrics["models"][name] = {
            "classification": classification_report(
                test["label"], predicted, labels=[0, 1],
                target_names=["real", "fake"], output_dict=True, zero_division=0
            ),
            "confusion_matrix": confusion_matrix(test["label"], predicted, labels=[0, 1]).tolist(),
        }
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--cutoff", required=True)
    p.add_argument("--holdout-publisher", action="append", required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    try:
        result = json.dumps(evaluate(pd.read_csv(args.csv), args.cutoff, args.holdout_publisher), indent=2)
    except ValueError as error:
        p.error(str(error))
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
