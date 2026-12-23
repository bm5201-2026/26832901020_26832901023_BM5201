"""Reranker puanlarını değerlendirir. Çalıştırma: python src/rerank_eval.py

Önce python src/candidates.py ve python src/rerank.py çalıştırılmalıdır.
GPU gerektirmez. Puanı hazır olan tüm modeller değerlendirilir.

Her model için iki ayar raporlanır:
  model      yalnızca model puanı (w = 0)
  birlesik   puan = w * BM25 + (1 - w) * model; iki puan da soru içinde 0-1
             aralığına ölçeklenir
Ağırlık w (0, 0,1, ..., 1) ve kanıt seçim kuralı (bm25.RULES) yalnızca
eğitimde, cevaplanabilir sorulardaki ortalama F1'e göre seçilir. Modeller
eğitilmediği için eğitim verisi ayar seçiminde tarafsızdır. Doğrulama seçimden
sonra bir kez değerlendirilir. "bm25" satırı aynı aday listesinde yalnızca BM25
sırasıdır ve Ek 1'deki yeni baseline ile aynı sonucu vermelidir.

Çıktılar outputs/rerank/ altında:
  train_tuning.csv        eğitimdeki tüm (w, kural) birleşimleri
  validation.csv          resmî puanlayıcı ve sıralama ölçüleri
  validation_bootstrap.json  her ayarın BM25'e göre farkı (makale düzeyinde)
  predictions/            doğrulama ve test tahminleri
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import bootstrap

from bm25 import RULES, load_experiment, select
from candidates import DEST, read
from official_scoring import eval_retrieval
from rerank import MODELS
from score_bm25 import reference

WEIGHTS = [round(w, 1) for w in np.arange(0, 1.01, 0.1)]
CUTOFFS = (1, 2, 5, 10)


def attach(rows, name, split):
    if name == "bm25":
        return {r["qa_id"]: [c["bm25"] for c in r["candidates"]] for r in rows}
    path = DEST / f"scores_{name}_{split}.jsonl"
    scores = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        scores[item["qa_id"]] = item["scores"]
    for r in rows:
        if len(scores[r["qa_id"]]) != len(r["candidates"]):
            raise ValueError(f"{path}: {r['qa_id']} aday sayısı uyuşmuyor")
    return scores


def scale(x):
    x = np.asarray(x, float)
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.zeros_like(x)


def ranking(row, scores, w):
    bm25 = scale([c["bm25"] for c in row["candidates"]])
    s = np.round(w * bm25 + (1 - w) * scale(scores), 9)
    # Eşit puanlarda BM25 sırası belirler.
    order = sorted(range(len(s)), key=lambda i: (-s[i], row["candidates"][i]["bm25_rank"]))
    return [(row["candidates"][i]["type"], row["candidates"][i]["id"]) for i in order]


def per_question(rows, scores, w, rule):
    out = []
    for r in rows:
        gold = {tuple(g) for g in r["gold"]}
        if not gold:
            continue
        keys = ranking(r, scores[r["qa_id"]], w)
        chosen = select(keys, rule)
        pos = sorted(keys.index(k) + 1 for k in gold if k in keys)
        row = {"qa_id": r["qa_id"], "paper": r["paper_id"], "qa_type": r["qa_pair_type"],
               "f1": 2 * len(set(chosen) & gold) / (len(chosen) + len(gold)),
               "mrr": 1 / pos[0] if pos else 0.0}
        for k in CUTOFFS:
            row[f"recall@{k}"] = sum(p <= k for p in pos) / len(gold)
        out.append(row)
    return pd.DataFrame(out)


def tune(rows, scores, name):
    grid = []
    for w in ([1.0] if name == "bm25" else WEIGHTS):
        for rule in RULES:
            grid.append({"system": name, "w": w, "rule": rule,
                         "train_f1": per_question(rows, scores, w, rule)["f1"].mean()})
    grid = pd.DataFrame(grid)
    # En yüksek eğitim F1'i; eşitlikte daha küçük w (model puanına daha çok ağırlık).
    best = grid.sort_values(["train_f1", "w"], ascending=[False, True])
    choices = {"birlesik" if name != "bm25" else "bm25": best.iloc[0].to_dict()}
    if name != "bm25":
        choices["model"] = best[best.w == 0].iloc[0].to_dict()
    return grid, choices


def predictions(rows, scores, w, rule):
    return pd.DataFrame([{"qa_id": r["qa_id"], "evidence_ids": json.dumps(
        [uid for _, uid in select(ranking(r, scores[r["qa_id"]], w), rule)])} for r in rows])


def official(frame, questions, indices):
    with TemporaryDirectory() as folder:
        ref, res = Path(folder) / "ref", Path(folder) / "res"
        ref.mkdir()
        res.mkdir()
        pd.DataFrame([reference(q, indices[q["paper_id"]].keys) for q in questions]).to_csv(
            ref / "reference.csv", index=False)
        frame.to_csv(res / "predictions.csv", index=False)
        return {k: round(v, 4) for k, v in eval_retrieval.compute(folder).items()}


def paired_bootstrap(new, old):
    # Makale başına üç cevaplanabilir soru var. Makale ortalamaları örneklenir.
    diff = new.set_index("qa_id")["f1"] - old.set_index("qa_id")["f1"]
    papers = new.set_index("qa_id")["paper"]
    per_paper = diff.groupby(papers).mean().to_numpy()
    ci = bootstrap((per_paper,), np.mean, method="percentile", n_resamples=10000,
                   rng=np.random.default_rng(42)).confidence_interval
    return {"mean_difference": float(diff.mean()), "ci_low": float(ci.low), "ci_high": float(ci.high),
            "increased": int((diff > 1e-12).sum()), "decreased": int((diff < -1e-12).sum()),
            "unchanged": int((diff.abs() <= 1e-12).sum())}


def main():
    systems = ["bm25"] + [m for m in MODELS
                          if all((DEST / f"scores_{m}_{s}.jsonl").exists() for s in ("train", "validation"))]
    print("Değerlendirilecek:", ", ".join(systems))
    train, val = read("train"), read("validation")
    test = read("test") if (DEST / "candidates_test.jsonl").exists() else None
    questions, indices = load_experiment("validation")
    out = DEST / "predictions"
    out.mkdir(exist_ok=True)

    grids, table, details = [], [], {}
    for name in systems:
        grid, choices = tune(train, attach(train, name, "train"), name)
        grids.append(grid)
        val_scores = attach(val, name, "validation")
        test_scores = attach(test, name, "test") if test and (name == "bm25" or (
            DEST / f"scores_{name}_test.jsonl").exists()) else None
        for kind, c in choices.items():
            label = name if kind == "bm25" else f"{name}|{kind}"
            frame = predictions(val, val_scores, c["w"], c["rule"])
            frame.to_csv(out / f"validation_{label.replace('|', '_')}.csv", index=False)
            s = official(frame, questions, indices)
            pq = per_question(val, val_scores, c["w"], c["rule"])
            details[label] = pq
            table.append({"system": label, "w": c["w"], "rule": c["rule"], "train_f1": c["train_f1"],
                          "macro_f1": s["retrieval_answerable.macro_f1"],
                          "infinite_f1": s["retrieval_qa_type.infinite.macro_f1"],
                          "binary_f1": s["retrieval_qa_type.finite_binary.macro_f1"],
                          "nonbinary_f1": s["retrieval_qa_type.finite_non_binary.macro_f1"],
                          **pq[["mrr"] + [f"recall@{k}" for k in CUTOFFS]].mean().to_dict()})
            if test_scores:
                predictions(test, test_scores, c["w"], c["rule"]).to_csv(
                    out / f"test_{label.replace('|', '_')}.csv", index=False)
    pd.concat(grids).to_csv(DEST / "train_tuning.csv", index=False)
    result = pd.DataFrame(table)
    result.to_csv(DEST / "validation.csv", index=False)
    boot = {label: paired_bootstrap(pq, details["bm25"]) for label, pq in details.items() if label != "bm25"}
    (DEST / "validation_bootstrap.json").write_text(json.dumps(boot, indent=2), encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(result.round(4).to_string(index=False))
    for label, b in boot.items():
        print(f"{label}: BM25'e göre {100 * b['mean_difference']:+.2f} puan "
              f"[%95 GA {100 * b['ci_low']:+.2f}, {100 * b['ci_high']:+.2f}]")


if __name__ == "__main__":
    main()
