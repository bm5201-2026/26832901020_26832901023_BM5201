"""Makale içi BM25. Etiketleri yalnızca değerlendirmede kullanır."""
import json
import re
from statistics import mean
from time import perf_counter

import pandas as pd
from rank_bm25 import BM25Plus

from dataset_analysis import OUTPUT, SPLIT_DIR, iter_paragraphs, load_split

K1, B = 1.5, 0.75
CUTOFFS = (1, 3, 5, 10, 20)
DEST = OUTPUT / "bm25_plus"

# Yerel doğrulama: 53 makale, 212 soru. Kanıtı olmayan 53 soru sıralama
# metriklerine katılmadı. 159 soruda paragraf ve görsel açıklamalarını birlikte
# sıraladık. Tüm yöntemlerde aynı sorgu, adaylar, k1=1.5 ve b=0.75 kullanıldı.
#
# Yöntem         MRR     Recall@5   Recall@10   Recall@20   İlk 10'da tüm kanıtlar
# Kendi BM25    0.7988    69.81%      79.45%      84.59%         97/159
# BM25Okapi     0.7858    68.03%      76.31%      84.17%         90/159
# BM25L         0.5018    39.94%      52.94%      67.09%         45/159
# BM25Plus      0.7964    69.50%      79.77%      84.59%         98/159
#
# Bir soru birden fazla kanıt gerektirebildiği için ilk 10 adayda kaç kanıt
# bulduğumuza öncelik verdik. BM25Plus bu ölçütte en yüksek sonucu verdi.
# Kendi BM25 kodumuz MRR ve Recall@5'te biraz önde. Recall@20 eşit.
# İlk 10'daki fark yalnızca bir soru. Hazır kütüphanenin hesaplamaları
# sadeleştirmesi de BM25Plus seçiminde etkili oldu.
# Okapi ve BM25L bu veride ilk 10'da daha fazla kanıt kaçırdı.
# Bunlar yerel karşılaştırma sonuçlarıdır. Diğer veri kümelerine genellenemez.


def tokens(text):
    # Büyük-küçük harf farkını kaldırıp metni kelimelere ayırıyoruz.
    return re.findall(r"[^\W_]+", (text or "").casefold())


def candidates(paper):
    # Demo ve deneyler aynı adayları kullanır. Tür ve kimlik birlikte anahtardır.
    texts = {("paragraph", p["id"]): p["paragraph"]
             for p in iter_paragraphs(paper["text"]["sections"])}
    texts.update({("image", i["image_id"]): i["caption"] for i in paper["images"]})
    return texts


def build_index(paper):
    texts = candidates(paper)
    model = BM25Plus([tokens(text) for text in texts.values()], k1=K1, b=B, delta=1.0)
    # Noktalama dışında metni olmayan adaylarda b=1 iken 0/0 oluşur.
    # İndeks kurulduktan sonra paydadaki uzunluğu düzeltiyoruz. Kelime
    # sayımları, ortalama uzunluk ve aday kimlikleri aynı kalıyor.
    model.doc_len = [length or 1 for length in model.doc_len]
    return model, list(texts)


def evidence_ids(q):
    # Etiketler sadece değerlendirmede kullanılır.
    gold = {(t, uid) for t in ("image", "paragraph") for uid in q[t + "_ids"]}
    if bool(gold) == q["unanswerable"]:
        raise ValueError(q["qa_id"])
    return gold


def load_experiment(split):
    # Aynı makalenin eğitim ve doğrulamada yer almasını önlüyoruz.
    questions, papers = load_split(split)
    saved = set(json.loads((SPLIT_DIR / f"{split}_paper_ids.json").read_bytes()))
    other = "train" if split == "validation" else "validation"
    other_ids = set(json.loads((SPLIT_DIR / f"{other}_paper_ids.json").read_bytes()))
    if saved != set(papers) or saved & other_ids:
        raise ValueError("Makale ayrımını kontrol edin.")
    return questions, {pid: build_index(paper) for pid, paper in papers.items()}


def rank(index, question):
    model, ids = index
    # Önceki deneyle tutarlı olması için her sorgu kelimesini bir kez sayıyoruz.
    scores = model.get_scores(sorted(set(tokens(question))))
    # Eşit puanlarda aday türü ve kimliği sıralamayı belirler.
    return sorted(zip(ids, scores.tolist()), key=lambda item: (-item[1], item[0]))


def evaluate(ranked, gold):
    # Boş kanıt kümesi için sıralama ölçüleri tanımsızdır.
    if not gold:
        return {}
    ranks = [r for r, key in enumerate(ranked, 1) if key in gold]
    if len(ranks) != len(gold):
        raise ValueError("Bazı kanıtlar adaylar arasında yok.")
    result = {"mrr": 1 / ranks[0]}
    for k in CUTOFFS:
        hits = sum(r <= k for r in ranks)
        result[f"recall@{k}"] = hits / len(gold)
        result[f"all_found@{k}"] = int(hits == len(gold))
        result[f"precision@{k}"] = hits / min(k, len(ranked))
    return result


def main():
    questions, indices = load_experiment("validation")
    outputs, details = [], []
    groups = {"combined": [], "image": [], "paragraph": []}
    for q in questions:
        pid = q["paper_id"]
        start = perf_counter()
        ranking = rank(indices[pid], q["question"])
        elapsed = (perf_counter() - start) * 1000
        outputs.append({"qa_id": q["qa_id"], "paper_id": pid, "question": q["question"],
                        "ranking": [{"type": t, "id": uid, "score": score}
                                    for (t, uid), score in ranking]})
        gold = evidence_ids(q)
        row = {"qa_id": q["qa_id"], "paper_id": pid, "gold_count": len(gold),
               "candidates": len(ranking), "ranking_ms": elapsed}
        # Görsel ve paragraf başarısını kendi aday türleri içinde de ölçüyoruz.
        for group in groups:
            keys = [key for key, _ in ranking if group == "combined" or key[0] == group]
            relevant = {key for key in gold if group == "combined" or key[0] == group}
            values = evaluate(keys, relevant)
            if values:
                groups[group].append(values)
            if group == "combined":
                row.update(values)
        details.append(row)

    metrics = {"model": "BM25Plus", "delta": 1.0, "split": "validation", "papers": len(indices), "questions": len(details),
               "no_gold_excluded": len(details) - len(groups["combined"]),
               "k1": K1, "b": B, "query": "question", "fields": ["caption", "paragraph"],
               "mean_ranking_ms": mean(r["ranking_ms"] for r in details)}
    for group, values in groups.items():
        metrics[group] = {"questions": len(values),
                          **{k: mean(v[k] for v in values) for k in values[0]}}
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / "rankings.jsonl").open("w", encoding="utf-8") as f:
        for output in outputs:
            f.write(json.dumps(output, ensure_ascii=False) + "\n")
    pd.DataFrame(details).to_csv(DEST / "per_question.csv", index=False, encoding="utf-8-sig")
    (DEST / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("BM25Plus | validation")
    print(json.dumps(metrics["combined"], indent=2))


if __name__ == "__main__":
    main()
