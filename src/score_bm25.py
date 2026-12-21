import json
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd

from bm25_baseline import B, K1, load_experiment, rank
from dataset_analysis import OUTPUT
from official_scoring import eval_retrieval

DEST = OUTPUT / "official_validation"
TOP_K = 2  # Eğitimde kanıtı olan 630 sorunun 572'sinde iki doğru aday vardı.


def reference(q, ids):
    # Etiketler sadece puanlayıcıya gider. Aday havuzu makalenin tamamıdır.
    row = {key: q[key] for key in ("qa_id", "paper_id", "qa_pair_type")}
    for kind in ("paragraph", "image"):
        key = kind + "_ids"
        row["gold_" + key] = json.dumps(q[key])
        row["candidate_" + key] = json.dumps([uid for t, uid in ids if t == kind])
    return row


def predict(q, index, k1, b):
    # İki ayarda da aynı soru metni ve aynı seçim kuralı kullanılır.
    # Testte bilinmeyen unanswerable alanına bakarak boş liste üretmiyoruz.
    model, _ = index
    model.k1, model.b = k1, b
    ranked = rank(index, q["question"])
    ids = [uid for (_, uid), _ in ranked[:TOP_K]]
    return {"qa_id": q["qa_id"], "evidence_ids": json.dumps(ids)}


def main():
    questions, indices = load_experiment("validation")
    # Ayar seçimini doğrulama puanlarına göre tekrarlamıyoruz.
    grid = pd.read_csv(OUTPUT / "bm25_grid/train_grid.csv")
    best = grid.loc[grid["recall@10"].idxmax()]
    settings = {"default": (K1, B), "tuned": (best.k1, best.b)}
    DEST.mkdir(parents=True, exist_ok=True)
    comparison = []

    # Codabench, referans ve tahminleri ref/ ve res/ altında bekliyor.
    # Doğru etiketlerin tahmin dosyalarına karışmaması için geçici dizin kullanıyoruz.
    with TemporaryDirectory() as folder:
        ref, res = Path(folder) / "ref", Path(folder) / "res"
        ref.mkdir()
        res.mkdir()
        refs = [reference(q, indices[q["paper_id"]][1]) for q in questions]
        pd.DataFrame(refs).to_csv(ref / "reference.csv", index=False)

        for name, (k1, b) in settings.items():
            rows = [predict(q, indices[q["paper_id"]], k1, b) for q in questions]
            path = res / "predictions.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            # Yarışmanın yalnızca kanıt bulma modülü çalışır. scoring.py gibi
            # dört ondalığa yuvarlıyoruz. Ham metrik adlarını koruyoruz.
            scores = eval_retrieval.compute(folder)
            scores = {k: round(v, 4) for k, v in scores.items()}
            (DEST / f"{name}_predictions.csv").write_bytes(path.read_bytes())
            (DEST / f"{name}_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
            comparison.append({
                "model": name, "k1": k1, "b": b, "top_k": TOP_K,
                "questions": scores["retrieval_num_instances"],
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
