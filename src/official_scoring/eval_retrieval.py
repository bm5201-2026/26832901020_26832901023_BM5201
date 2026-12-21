"""Evidence retrieval scoring pipeline."""

import json
import os
from typing import Any
from sklearn.metrics import precision_recall_fscore_support
from .utils import (
    FormatError,
    load_predictions,
    mean,
    read_csv,
    resolve_dirs,
    sanitize,
    score_all,
    validate_submission,
)

PRF = ("precision", "recall", "f1")

BREAKDOWNS = (
    ("modality", "gold_modality"),
    ("qa_type", "qa_type_group"),
)

REFERENCE_COLUMNS = {
    "qa_id",
    "gold_paragraph_ids",
    "gold_image_ids",
    "candidate_paragraph_ids",
    "candidate_image_ids",
}


def parse_id_list(cell: str, qa_id: str, column: str) -> list[str]:
    """Parse one prediction cell: it must be a JSON list of strings ([] allowed)."""
    text = str(cell).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = None
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        shown = text if len(text) <= 60 else text[:57] + "..."
        raise FormatError(
            f"qa_id={qa_id}, column {column}: expected a JSON list of strings "
            f'(e.g. ["id1", "id2"] or []), got: {shown!r}'
        )
    return value


def parse_ref_list(cell: str) -> list[str]:
    value = json.loads(cell) if str(cell).strip() else []
    return list(value)


def categorize(gold_para: list[str], gold_img: list[str]) -> str:
    if not gold_para and not gold_img:
        return "unanswerable"
    if gold_img and not gold_para:
        return "image_only"
    if gold_img and gold_para:
        return "image_and_paragraph"
    return "paragraph_only"


def build_binary_vectors(
    all_ids: list[str],
    predicted_ids: list[str],
    gold_ids: list[str],
    name: str = "instance",
) -> tuple[list[int], list[int]]:
    all_set = set(all_ids)
    pred_set = set(predicted_ids)
    gold_set = set(gold_ids)
    # gold ids must be in the candidate pool
    unknown_gold = gold_set - all_set
    if unknown_gold:
        raise ValueError(
            f"{name}: found gold ids outside the candidate pool - {sorted(unknown_gold)}"
        )
    # predicted ids outside the pool are valid wrong
    extra_pred = sorted(pred_set - all_set)
    vector_ids = list(all_ids) + extra_pred
    y_true = [1 if cid in gold_set else 0 for cid in vector_ids]
    y_pred = [1 if cid in pred_set else 0 for cid in vector_ids]
    return y_true, y_pred


def _confusion_counts(y_true: list[int], y_pred: list[int]) -> tuple[int, int, int]:
    pairs = list(zip(y_true, y_pred))
    tp = sum(1 for t, p in pairs if t == 1 and p == 1)
    fp = sum(1 for t, p in pairs if t == 0 and p == 1)
    fn = sum(1 for t, p in pairs if t == 1 and p == 0)
    return tp, fp, fn


def _unanswerable_metrics(y_pred: list[int]) -> dict[str, float]:
    """Unanswerable question: correct if the prediction is also empty."""
    fp = sum(y_pred)
    score = 1.0 if fp == 0 else 0.0
    return {
        "precision": score,
        "recall": score,
        "f1": score,
        "tp": 0,
        "fp": fp,
        "fn": 0,
    }


def compute_instance_metrics(
    y_true: list[int], y_pred: list[int], gold_ids: list[str]
) -> dict[str, float]:
    """Returns precision, recall, f1 and the tp/fp/fn counts for one instance."""
    if not gold_ids:
        return _unanswerable_metrics(y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    tp, fp, fn = _confusion_counts(y_true, y_pred)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _read_prediction(ref: dict[str, Any], pred_row: dict[str, str] | None) -> list[str]:
    qa_id = ref["qa_id"]
    if pred_row is None:
        raise FormatError(f"qa_id={qa_id}: missing from predictions.csv")
    ids = parse_id_list(pred_row["pred_evidence_ids"], qa_id, "evidence_ids")
    return list(set(ids))


def _gold_and_candidate_ids(ref: dict[str, Any]) -> tuple[list[str], list[str]]:
    gold_ids = ref["gold_paragraph_ids"] + ref["gold_image_ids"]
    all_ids = ref["candidate_paragraph_ids"] + ref["candidate_image_ids"]
    return gold_ids, all_ids


def _instance_name(ref: dict[str, Any]) -> str:
    return f"qa_id={ref['qa_id']} (paper_id={ref.get('paper_id', 'unknown')})"


def _row_labels(
    ref: dict[str, Any], gold_ids: list[str], y_true: list[int]
) -> dict[str, str]:
    qa_pair_type = ref.get("qa_pair_type", "")
    return {
        "qa_id": ref["qa_id"],
        "qa_pair_type": qa_pair_type,
        "qa_type_group": "unanswerable" if not gold_ids else qa_pair_type,
        "gold_modality": categorize(ref["gold_paragraph_ids"], ref["gold_image_ids"]),
        "answerability": "unanswerable" if sum(y_true) == 0 else "answerable",
    }


def score_row(ref: dict[str, Any], pred_row: dict[str, str] | None) -> dict[str, Any]:
    predicted_ids = _read_prediction(ref, pred_row)
    gold_ids, all_ids = _gold_and_candidate_ids(ref)

    y_true, y_pred = build_binary_vectors(
        all_ids, predicted_ids, gold_ids, name=_instance_name(ref)
    )
    metrics = compute_instance_metrics(y_true, y_pred, gold_ids)

    return {
        **_row_labels(ref, gold_ids, y_true),
        "y_true": y_true,
        "y_pred": y_pred,
        **metrics,
    }


def _parse_reference_row(rec: dict[str, str]) -> dict[str, Any]:
    return {
        "qa_id": rec["qa_id"].strip(),
        "paper_id": rec.get("paper_id", ""),
        "qa_pair_type": rec.get("qa_pair_type", ""),
        "gold_paragraph_ids": parse_ref_list(rec["gold_paragraph_ids"]),
        "gold_image_ids": parse_ref_list(rec["gold_image_ids"]),
        "candidate_paragraph_ids": parse_ref_list(rec["candidate_paragraph_ids"]),
        "candidate_image_ids": parse_ref_list(rec["candidate_image_ids"]),
    }


def load_reference(path: str) -> dict[str, dict[str, Any]]:
    df = read_csv(path)
    df = df.rename(
        columns={"paragraph_ids": "gold_paragraph_ids", "image_ids": "gold_image_ids"}
    )
    missing = REFERENCE_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"reference.csv is missing required column(s): {sorted(missing)}. "
            "Expected: qa_id, paragraph_ids (or gold_paragraph_ids), image_ids (or gold_image_ids), "
            "candidate_paragraph_ids, candidate_image_ids."
        )
    parsed = (_parse_reference_row(rec) for rec in df.to_dict("records"))
    return {row["qa_id"]: row for row in parsed}


def aggregate(rows: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, float]]:
    if not rows:
        z = {k: 0.0 for k in PRF}
        return dict(z), dict(z)

    macro = {k: mean(r[k] for r in rows) for k in PRF}

    all_y_true = [v for r in rows for v in r["y_true"]]
    all_y_pred = [v for r in rows for v in r["y_pred"]]
    mp, mr, mf, _ = precision_recall_fscore_support(
        all_y_true, all_y_pred, average="binary", zero_division=0
    )
    micro = {"precision": float(mp), "recall": float(mr), "f1": float(mf)}
    return macro, micro


def _macro_micro_scores(
    rows: list[dict[str, Any]], prefix: str = ""
) -> dict[str, float]:
    macro, micro = aggregate(rows)
    return {
        **{f"{prefix}macro_{k}": macro[k] for k in PRF},
        **{f"{prefix}micro_{k}": micro[k] for k in PRF},
    }


def answerable_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
    return _macro_micro_scores(rows, "answerable.")


def unanswerable_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}
    return {"unanswerable.accuracy": mean(r["f1"] for r in rows)}


def breakdown_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Macro + micro precision/recall/f1 per group (modality, qa type)."""
    scores: dict[str, float] = {}
    for prefix, group_key in BREAKDOWNS:
        for value in sorted({r[group_key] for r in rows if r[group_key]}):
            sub = [r for r in rows if r[group_key] == value]
            base = f"{prefix}.{sanitize(value)}."
            scores.update(_macro_micro_scores(sub, base))
    return scores


def compute_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
    answerable = [r for r in rows if r["answerability"] == "answerable"]
    unanswerable = [r for r in rows if r["answerability"] == "unanswerable"]
    return {
        **answerable_scores(answerable),
        **unanswerable_scores(unanswerable),
        **breakdown_scores(answerable),
        "num_instances": len(rows),
    }


def compute(input_dir: str) -> dict[str, float] | None:
    """Return retrieval scores (keys prefixed 'retrieval_'), or None if not submitted."""
    submit_dir, truth_dir = resolve_dirs(input_dir)

    refs = load_reference(os.path.join(truth_dir, "reference.csv"))
    preds, dups = load_predictions(
        os.path.join(submit_dir, "predictions.csv"), "evidence_ids", "pred_evidence_ids"
    )
    if preds is None:
        return None

    rows, row_errors = score_all(refs, preds, score_row)
    validate_submission(refs, preds, dups, row_errors)

    return {f"retrieval_{k}": v for k, v in compute_scores(rows).items()}
