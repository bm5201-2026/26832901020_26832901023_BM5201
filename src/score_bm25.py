"""Resmî puanlayıcıyla yerel doğrulama. Çalıştırma: python src/score_bm25.py

Önce python src/bm25_experiments.py çalıştırılmalıdır. Yeni ayar
outputs/bm25/selection.json dosyasından okunur. Doğrulama puanlarına göre
yeniden seçim yapılmaz.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from bm25 import load_experiment, rank, select
from bm25_experiments import OLD
from dataset_analysis import OUTPUT
from official_scoring import eval_retrieval

DEST = OUTPUT / "official_validation"


def reference(q, keys):
    # Etiketler yalnızca puanlayıcıya gider. Aday havuzu makalenin tamamıdır.
    row = {key: q[key] for key in ("qa_id", "paper_id", "qa_pair_type")}
    for kind in ("paragraph", "image"):
        row[f"gold_{kind}_ids"] = json.dumps(q[f"{kind}_ids"])
        row[f"candidate_{kind}_ids"] = json.dumps([uid for t, uid in keys if t == kind])
    return row


def predict(q, index, config):
    # Testte bilinmeyen unanswerable alanına bakarak boş liste üretmiyoruz.
    variant, k1, b, rule = config
    keys = [key for key, _ in rank(index, index.query(q["question"]), variant, k1, b)]
    return {"qa_id": q["qa_id"], "evidence_ids": json.dumps([uid for _, uid in select(keys, rule)])}


def main():
    final = json.loads((OUTPUT / "bm25/selection.json").read_text(encoding="utf-8"))["final"]
    configs = dict(OLD, yeni=(final["variant"], final["k1"], final["b"], final["rule"]))
    questions, indices = load_experiment("validation")
    DEST.mkdir(parents=True, exist_ok=True)
    comparison = []

    # Codabench, referans ve tahminleri ref/ ve res/ altında bekliyor.
    with TemporaryDirectory() as folder:
        ref, res = Path(folder) / "ref", Path(folder) / "res"
        ref.mkdir()
        res.mkdir()
        refs = [reference(q, indices[q["paper_id"]].keys) for q in questions]
        pd.DataFrame(refs).to_csv(ref / "reference.csv", index=False)
        for name, config in configs.items():
            rows = [predict(q, indices[q["paper_id"]], config) for q in questions]
            path = res / "predictions.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            # scoring.py gibi dört ondalığa yuvarlıyoruz.
            scores = {k: round(v, 4) for k, v in eval_retrieval.compute(folder).items()}
            (DEST / f"{name}_predictions.csv").write_bytes(path.read_bytes())
            (DEST / f"{name}_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
            comparison.append({
                "model": name, "variant": config[0], "k1": config[1], "b": config[2],
                "rule": config[3], "questions": scores["retrieval_num_instances"],
                "macro_f1": scores["retrieval_answerable.macro_f1"],
                "micro_f1": scores["retrieval_answerable.micro_f1"],
                "infinite_f1": scores["retrieval_qa_type.infinite.macro_f1"],
                "binary_f1": scores["retrieval_qa_type.finite_binary.macro_f1"],
                "nonbinary_f1": scores["retrieval_qa_type.finite_non_binary.macro_f1"],
                "unanswerable_acc": scores["retrieval_unanswerable.accuracy"],
            })
    results = pd.DataFrame(comparison)
    results.to_csv(DEST / "comparison.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
