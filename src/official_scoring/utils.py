"""Helpers shared by the evidence retrieval and answer generation scripts."""

import os
import re

import pandas as pd


class FormatError(ValueError):
    """The submission violates the required format; the whole submission is rejected."""


def sanitize(value) -> str:
    """Make a group value safe to use inside a score key."""
    return re.sub(r"\W+", "_", str(value)).strip("_") or "unknown"


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def resolve_dirs(input_dir: str) -> tuple[str, str]:
    submit_dir = os.path.join(input_dir, "res")
    truth_dir = os.path.join(input_dir, "ref")
    for d in (submit_dir, truth_dir):
        if not os.path.isdir(d):
            raise FileNotFoundError(f"{d} doesn't exist")
    return submit_dir, truth_dir


def dedupe_by_qa_id(records: list) -> tuple[dict, list]:
    by_id, dups = {}, []
    for rec in records:
        qa_id = rec["qa_id"].strip()
        if qa_id in by_id:
            dups.append(qa_id)
        else:
            by_id[qa_id] = rec
    return by_id, dups


def load_predictions(path: str, column: str, renamed: str) -> tuple[dict | None, list]:
    if not os.path.isfile(path):
        raise FormatError(
            "predictions.csv not found. The zip must contain a file named predictions.csv "
            "at its top level."
        )
    try:
        df = read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise FormatError(
            "predictions.csv could not be read. It must be a UTF-8, comma-separated CSV "
            "with a header row, and cells containing commas (such as id lists) must be "
            "quoted. Write it with pandas to_csv() or csv.writer, which quote "
            f"automatically. Details: {e}"
        ) from e
    if "qa_id" not in df.columns:
        raise FormatError("predictions.csv is missing required column: qa_id.")
    if column not in df.columns:
        return None, []

    records = df.rename(columns={column: renamed}).to_dict("records")
    return dedupe_by_qa_id(records)


def score_all(refs: dict, preds: dict, score_fn) -> tuple[list, list]:
    rows, errors = [], []
    for qa_id, ref in refs.items():
        try:
            rows.append(score_fn(ref, preds.get(qa_id)))
        except FormatError as e:
            errors.append(str(e))
    return rows, errors


def duplicate_errors(dups: list) -> list:
    errors = [f"qa_id={q}: appears more than once" for q in dups[:5]]
    if len(dups) > 5:
        errors.append(f"... {len(dups) - 5} more duplicated qa_ids")
    return errors


def unknown_id_errors(refs: dict, preds: dict) -> list:
    unknown = sorted(set(preds) - set(refs))
    if not unknown:
        return []
    return [f"{len(unknown)} qa_id(s) not in the test set, e.g. {unknown[:3]}"]


def raise_if_invalid(errors: list) -> None:
    if not errors:
        return
    shown = "\n  ".join(errors[:10])
    more = f"\n  ... and {len(errors) - 10} more" if len(errors) > 10 else ""
    raise FormatError(
        f"Invalid submission ({len(errors)} problem(s)). "
        f"Fix predictions.csv and resubmit.\n  {shown}{more}"
    )


def validate_submission(refs: dict, preds: dict, dups: list, row_errors: list) -> None:
    """Raise if there are duplicate ids, unknown ids or per-row format errors."""
    raise_if_invalid(
        duplicate_errors(dups) + unknown_id_errors(refs, preds) + row_errors
    )
