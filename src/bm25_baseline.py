"""Makale içi BM25. Etiketleri yalnızca değerlendirmede kullanır."""
import csv
import json
import math
import re
from collections import Counter
from statistics import mean
from time import perf_counter

from dataset_analysis import OUTPUT, SPLIT_DIR, iter_paragraphs, load_split

K1, B = 1.5, 0.75
CUTOFFS = (1, 3, 5, 10, 20)
DEST = OUTPUT / "bm25"


def tokens(text):
    return re.findall(r"[^\W_]+", (text or "").casefold())


def build_index(paper):
    docs = {("paragraph", p["id"]): Counter(tokens(p["paragraph"]))
            for p in iter_paragraphs(paper["text"]["sections"])}
    docs.update({("image", i["image_id"]): Counter(tokens(i["caption"]))
                 for i in paper["images"]})
    n = len(docs)
    lengths = {key: sum(tf.values()) for key, tf in docs.items()}
    avg = mean(lengths.values()) or 1
    df = Counter(word for tf in docs.values() for word in tf)
    index = {}
    for key, tf in docs.items():
        norm = K1 * (1 - B + B * lengths[key] / avg)
        index[key] = {
            word: math.log1p((n - df[word] + .5) / (df[word] + .5))
            * freq * (K1 + 1) / (freq + norm)
            for word, freq in tf.items()
        }
    return index


def rank(index, question):
    terms = sorted(set(tokens(question)))
    scores = [(key, sum(weights.get(t, 0.0) for t in terms))
              for key, weights in index.items()]
    return sorted(scores, key=lambda item: (-item[1], item[0]))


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
    questions, papers = load_split("validation")
    saved = set(json.loads((SPLIT_DIR / "validation_paper_ids.json").read_bytes()))
    train = set(json.loads((SPLIT_DIR / "train_paper_ids.json").read_bytes()))
    if saved != set(papers) or saved & train:
        raise ValueError("Kayıtlı doğrulama ayrımını kontrol edin.")
    indices = {pid: build_index(paper) for pid, paper in papers.items()}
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
        gold = {(t, uid) for t in ("image", "paragraph") for uid in q[t + "_ids"]}
        if bool(gold) == q["unanswerable"]:
            raise ValueError(q["qa_id"])
        row = {"qa_id": q["qa_id"], "paper_id": pid, "gold_count": len(gold),
               "candidates": len(ranking), "ranking_ms": elapsed}
        for group in groups:
            keys = [key for key, _ in ranking if group == "combined" or key[0] == group]
            relevant = {key for key in gold if group == "combined" or key[0] == group}
            values = evaluate(keys, relevant)
            if values:
                groups[group].append(values)
            if group == "combined":
                row.update(values)
        details.append(row)

    metrics = {"split": "validation", "papers": len(papers), "questions": len(details),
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
    with (DEST / "per_question.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(max(details, key=len)))
        writer.writeheader()
        writer.writerows(details)
    (DEST / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics["combined"], indent=2))


if __name__ == "__main__":
    main()
