"""BM25 baseline deneyleri. Çalıştırma: python src/bm25_experiments.py

1. Kendi hesabımızın rank_bm25 0.2.2 ile aynı sıralamayı verdiğini doğrular.
2. Beş BM25 türü, 60 (k1, b) ayarı ve iki seçim kuralını eğitimde tarar.
3. Ayarı yalnızca eğitimdeki ortalama F1'e göre seçer.
4. Doğrulamayı seçimden sonra bir kez açar ve eski baseline ile karşılaştırır.
"""
import json
from itertools import product
from random import Random

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi, BM25Plus
from scipy.stats import bootstrap

from bm25 import (DEFAULT, LABELS, RULE_LABELS, RULES, VARIANTS, evidence_ids,
                  load_experiment, rank, ranking_metrics, select, selection_metrics, tokens)
from dataset_analysis import OUTPUT

# k1 için eski aralığın (0,5-2,5) üst sınırında kaldığımız için aralığı 10'a uzattık.
K_VALUES = (0.5, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0)
B_VALUES = (0, 0.25, 0.5, 0.75, 1)
# Önceki raporda kullanılan iki ayar: rank_bm25 BM25Plus ve ilk iki aday.
OLD = {"eski_varsayilan": ("bm25plus_lib", 1.5, 0.75, "top2"),
       "eski_secilen": ("bm25plus_lib", 2.5, 1.0, "top2")}
SUMMARY = ["f1", "mrr", "recall@2", "recall@5", "recall@10", "recall@20", "all_found@10",
           "image_recall", "paragraph_recall", "images_selected"]
DEST = OUTPUT / "bm25"


def answerable(split):
    questions, indices = load_experiment(split)
    items = []
    for q in questions:
        gold = evidence_ids(q)
        if gold:  # Kanıtı olmayan sorularda F1 ve Recall tanımsız.
            index = indices[q["paper_id"]]
            items.append((q, index, gold, index.query(q["question"])))
    return items


def evaluate(items, settings):
    # Her sıralamadan iki seçim kuralı türetilir. Sıralama bir kez hesaplanır.
    rows = []
    for q, index, gold, query in items:
        for variant, k1, b in settings:
            keys = [key for key, _ in rank(index, query, variant, k1, b)]
            base = dict(variant=variant, k1=k1, b=b, paper=q["paper_id"], qa_id=q["qa_id"],
                        qa_type=q["qa_pair_type"], **ranking_metrics(keys, gold))
            for rule in RULES:
                rows.append(dict(base, rule=rule, **selection_metrics(select(keys, rule), gold)))
    return pd.DataFrame(rows)


def library_check(items):
    """rank_bm25 ile aynı sıralamayı veriyor muyuz? δ sıralamayı değiştiriyor mu?"""
    def order(keys, values):
        values = np.round(values, 9)
        return sorted(keys, key=lambda k: (-values[keys.index(k)], k))

    result = {"questions": len(items), "bm25plus_lib_mismatch": 0, "okapi_mismatch": 0,
              "library_delta0_vs_delta1_changed": 0}
    for q, index, gold, query in items:
        corpus = [tokens(index.texts[k]) for k in index.keys]
        terms = query[0]
        for k1, b in (DEFAULT, (2.5, 1.0)):
            ours = {v: [k for k, _ in rank(index, query, v, k1, b)] for v in ("bm25plus_lib", "okapi")}
            libs = {"bm25plus_lib": BM25Plus(corpus, k1=k1, b=b, delta=1.0),
                    "okapi": BM25Okapi(corpus, k1=k1, b=b)}
            for name, lib in libs.items():
                lib.doc_len = [length or 1 for length in lib.doc_len]
                result[f"{name}_mismatch"] += order(index.keys, lib.get_scores(terms)) != ours[name]
            zero = BM25Plus(corpus, k1=k1, b=b, delta=0.0)
            zero.doc_len = [length or 1 for length in zero.doc_len]
            result["library_delta0_vs_delta1_changed"] += \
                order(index.keys, zero.get_scores(terms)) != \
                order(index.keys, libs["bm25plus_lib"].get_scores(terms))
    result["comparisons"] = 2 * len(items)
    return result


def summarize(rows, by=("variant", "k1", "b", "rule")):
    groups = rows.groupby(list(by), sort=False)
    return groups.size().rename("questions").to_frame().join(groups[SUMMARY].mean())


def paired_bootstrap(rows, new, old, column="f1"):
    # Her makalede üç cevaplanabilir soru var. Makale ortalamalarını geri
    # koyarak örneklemek aynı makalenin sorularını birlikte tutar.
    def pick(config):
        v, k1, b, rule = config
        sub = rows[(rows.variant == v) & (rows.k1 == k1) & (rows.b == b) & (rows.rule == rule)]
        return sub.set_index(["paper", "qa_id"])[column]
    diff = (pick(new) - pick(old)).dropna()
    per_paper = diff.groupby(level="paper")
    if per_paper.size().nunique() != 1:
        raise ValueError("Makale başına soru sayısı değişti. Bootstrap ağırlıklarını kontrol edin.")
    ci = bootstrap((per_paper.mean().to_numpy(),), np.mean, method="percentile",
                   n_resamples=10000, rng=np.random.default_rng(42)).confidence_interval
    return {"mean_difference": float(diff.mean()), "ci_low": float(ci.low), "ci_high": float(ci.high),
            "increased": int((diff > 1e-12).sum()), "unchanged": int((diff.abs() <= 1e-12).sum()),
            "decreased": int((diff < -1e-12).sum())}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    train, val = answerable("train"), answerable("validation")

    check = library_check(val)
    (DEST / "library_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    print("Kütüphane kontrolü:", check)

    # Eğitim taraması. Aynı makalenin soruları aynı grupta kalır.
    settings = list(product(VARIANTS, K_VALUES, B_VALUES))
    rows = evaluate(train, settings)
    papers = sorted(rows.paper.unique())
    Random(42).shuffle(papers)
    rows["fold"] = rows.paper.map({p: i % 5 + 1 for i, p in enumerate(papers)})
    folds = rows.pivot_table(index=["variant", "k1", "b", "rule"], columns="fold", values="f1",
                             sort=False).add_prefix("fold_").add_suffix("_f1")
    grid = summarize(rows).join(folds).sort_values("f1", ascending=False, kind="stable")
    grid.to_csv(DEST / "train_grid.csv", encoding="utf-8-sig")

    # Seçim yalnızca eğitimdeki ortalama F1'e göre yapılır.
    variant, k1, b, rule = grid.index[0]
    final = (variant, float(k1), float(b), rule)
    fold_cols = [c for c in grid.columns if c.startswith("fold_")]
    ranks = grid[fold_cols].rank(ascending=False, method="min")
    stability = {c: {"best": list(grid[c].idxmax()), "rank_of_final": int(ranks.loc[final, c]),
                     "of": len(grid)} for c in fold_cols}
    best_per = (grid.reset_index().groupby(["variant", "rule"], sort=False).head(1)
                .set_index(["variant", "k1", "b", "rule"]))

    # Doğrulama seçimden sonra bir kez açılır.
    configs = {f"{v}|{r}": (v, k1, b, r) for v, k1, b, r in best_per.index}
    # Tablo 1'in düzeltilmiş türlerle karşılığı. Seçimde kullanılmaz.
    configs.update({f"{v}|varsayilan": (v, *DEFAULT, "top2") for v in VARIANTS})
    configs.update(OLD)
    configs["yeni"] = final
    val_rows = evaluate(val, sorted({c[:3] for c in configs.values()}))
    keep = pd.MultiIndex.from_tuples(list(configs.values()), names=["variant", "k1", "b", "rule"])
    val_sum = summarize(val_rows).loc[keep]
    val_sum.insert(0, "config", list(configs))
    val_sum.to_csv(DEST / "validation.csv", encoding="utf-8-sig")
    qa_types = (val_rows.set_index(["variant", "k1", "b", "rule"]).loc[keep].reset_index()
                .groupby(["variant", "k1", "b", "rule", "qa_type"], sort=False).f1.mean().unstack())
    qa_types.to_csv(DEST / "validation_qa_type.csv", encoding="utf-8-sig")

    comparisons = {name: paired_bootstrap(val_rows, final, OLD[name]) for name in OLD}
    summary = {
        "selection_metric": "eğitimde cevaplanabilir sorularda ortalama soru başına F1 (iki kanıt)",
        "train_questions": len(train), "validation_questions": len(val),
        "final": dict(zip(["variant", "k1", "b", "rule"], final)),
        "final_label": f"{LABELS[final[0]]}, {RULE_LABELS[final[3]]}",
        "train_f1_final": float(grid.loc[final, "f1"]),
        "fold_stability": stability,
        "best_per_variant_rule": best_per[["f1", "recall@10"]].reset_index().to_dict("records"),
        "validation_vs_old": comparisons,
        "library_check": check,
    }
    (DEST / "selection.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\nSeçilen:", summary["final"], "| eğitim F1:", round(summary["train_f1_final"], 4))
    print("\nEğitimde her tür ve kural için en iyi ayar:\n", best_per[["f1", "recall@10"]].round(4))
    print("\nDoğrulama:\n", val_sum.round(4).to_string())
    print("\nSoru türü F1:\n", qa_types.round(4).to_string())
    print("\nYeni - eski (doğrulama F1):", json.dumps(comparisons, indent=2))
    print("\nGrup kararlılığı:", json.dumps(stability, indent=2))


if __name__ == "__main__":
    main()
