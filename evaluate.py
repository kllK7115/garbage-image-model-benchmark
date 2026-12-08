"""Evaluate six-class waste predictions from a CSV with actual,predicted columns."""

import argparse
import csv
import json

CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")


def evaluate(source):
    reader = csv.DictReader(source)
    if not {"actual", "predicted"}.issubset(reader.fieldnames or []):
        raise ValueError("CSV must have actual and predicted columns")
    matrix = {actual: dict.fromkeys(CLASSES, 0) for actual in CLASSES}
    for line, row in enumerate(reader, start=2):
        actual = (row["actual"] or "").strip().lower()
        predicted = (row["predicted"] or "").strip().lower()
        if actual not in matrix or predicted not in matrix:
            raise ValueError(f"Unknown or missing class on CSV line {line}")
        matrix[actual][predicted] += 1

    counts = {label: sum(matrix[label].values()) for label in CLASSES}
    if not all(counts.values()):
        raise ValueError("Each class must have at least one actual example")
    scores = {}
    for label in CLASSES:
        correct = matrix[label][label]
        predicted_count = sum(row[label] for row in matrix.values())
        scores[label] = {
            "support": counts[label],
            "precision": correct / predicted_count if predicted_count else 0.0,
            "recall": correct / counts[label],
            "f1": 2 * correct / (counts[label] + predicted_count),
        }
    return {
        "accuracy": sum(matrix[label][label] for label in CLASSES) / sum(counts.values()),
        "macro_f1": sum(score["f1"] for score in scores.values()) / len(CLASSES),
        "per_class": scores,
        "confusion_matrix_actual_rows": matrix,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions")
    args = parser.parse_args()
    try:
        with open(args.predictions, newline="", encoding="utf-8-sig") as source:
            output = evaluate(source)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(output, indent=2))
