"""BM25Plus parametre taraması. Çalıştırma: python src/bm25_grid.py"""
from itertools import product
from random import Random

import numpy as np
import pandas as pd
from scipy.stats import bootstrap

from bm25_baseline import K1, B, evidence_ids, evaluate, load_experiment, rank
from dataset_analysis import OUTPUT

# Kaynak: rank_bm25 0.2.2, BM25Plus.__init__ ve get_scores.
# Varsayılan k1=1.5, b=0.75, delta=1. Aynı sorguda delta her adaya aynı
# toplamı ekler. Sıralamayı değiştirmediği için sabit tutuyoruz.
# k1 dizisi, varsayılanın iki yanında sözcük tekrarına duyarlılığı sınar.
# b=0 uzunluk düzeltmesini kapatır, b=1 tam uygular. Ara değerleri de
# deniyoruz çünkü medyan tablo açıklaması 19, paragraf 62 sözcük (yerel EDA).
K_VALUES = (0.5, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5)
B_VALUES = (0, 0.25, 0.5, 0.75, 1)
DEFAULT = (K1, B)
DEST = OUTPUT / "bm25_grid"


METRICS = ["mrr", "recall@5", "recall@10", "recall@20", "all_found@10"]


def score(split, settings):
    questions, indices = load_experiment(split)
    rows = []
    for q in questions:
        gold = evidence_ids(q)
        if not gold:
            continue  # Kanıt yoksa Recall paydası sıfırdır.
        index = indices[q["paper_id"]]
        model, _ = index
        for k1, b in settings:
            # BM25Plus bu iki değeri puanlama sırasında okur. Aynı makalenin
            # kelimelerini her parametre çifti için yeniden saymaya gerek yok.
            model.k1, model.b = k1, b
            keys = [key for key, _ in rank(index, q["question"])]
            rows.append(dict(k1=k1, b=b, paper=q["paper_id"], qa_id=q["qa_id"],
                             **evaluate(keys, gold)))
    return pd.DataFrame(rows)


def summarize(rows):
    # Her soruya eşit ağırlık veriyoruz. Sıralamayı koruyarak eşitliklerde
    # varsayılan ayarı, ardından tarama sırasını tercih ediyoruz.
    groups = rows.groupby(["k1", "b"], sort=False)
    return groups.size().rename("questions").to_frame().join(groups[METRICS].mean())


def main():
    # İlk 10 dışındaki kanıtlar yeniden sıralayıcıya ulaşmayacağı için
    # seçim ölçütümüz eğitim sorularındaki ortalama Recall@10.
    settings = list(product(K_VALUES, B_VALUES))
    settings.remove(DEFAULT)
    train = score("train", [DEFAULT] + settings)
    # Aynı makalenin sorularını ayırmadan beş gruptaki kararlılığı inceliyoruz.
    papers = sorted(train.paper.unique())
    Random(42).shuffle(papers)
    train["fold"] = train.paper.map({p: f"fold_{i%5+1}_recall@10" for i, p in enumerate(papers)})
    folds = train.pivot_table(index=["k1", "b"], columns="fold", values="recall@10")
    grid = summarize(train).join(folds).sort_values("recall@10", ascending=False, kind="stable")
    best = grid.index[0]

    # Doğrulama yalnızca seçimden sonra açılır. Daha önce BM25 türü seçiminde
    # de kullanıldığı için bu sonuç bağımsız bir test puanı değildir.
    val = score("validation", list(dict.fromkeys([DEFAULT, best])))
    comparison = summarize(val)
    # Satır sırası değişse bile aynı sorunun iki puanını eşleştiriyoruz.
    scores = val.set_index(["k1", "b", "paper", "qa_id"])["recall@10"]
    paired = pd.DataFrame({"default": scores.xs(DEFAULT, level=["k1", "b"]), "selected": scores.xs(best, level=["k1", "b"])})
    paired["difference"] = paired.selected - paired.default

    # Her makalede üç cevaplanabilir soru var. Bu yüzden makale ortalamalarını
    # örneklemek sorulara eşit ağırlık verir ve aynı makalenin sorularını korur.
    groups = paired.groupby(level="paper").difference
    if groups.size().nunique() != 1:
        raise ValueError("Makale başına soru sayısı değişti. Bootstrap ağırlıklarını kontrol edin.")
    interval = bootstrap((groups.mean().to_numpy(),), np.mean, method="percentile",
                         n_resamples=10000, rng=np.random.default_rng(42)).confidence_interval

    DEST.mkdir(parents=True, exist_ok=True)
    grid.to_csv(DEST / "train_grid.csv", encoding="utf-8-sig")
    comparison.to_csv(DEST / "validation.csv", encoding="utf-8-sig")
    paired.to_csv(DEST / "paired_recall10.csv", encoding="utf-8-sig")
    print(comparison.to_string())
    print("Recall@10 farkı, %95 güven aralığı:", interval)
    return interval


if __name__ == "__main__":
    main()
