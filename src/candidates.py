"""Yeniden sıralama için aday listeleri. Çalıştırma: python src/candidates.py

Önce python src/bm25_experiments.py çalıştırılmalıdır. BM25 ayarı
outputs/bm25/selection.json dosyasından okunur.

Her soru için adaylar:
  * makalenin tüm görselleri (eğitim ve doğrulamada kanıtı olan her soruda en
    az bir görsel var; BM25 görselleri yalnızca kısa başlık yazısından tanıyor),
  * BM25'e göre en iyi PARAGRAPHS paragraf.
Eğitimde bu liste kanıtların %97,15'ini, BM25'in ilk 20 adayı ise %84,98'ini
içeriyordu.

Çıktı: outputs/rerank/candidates_{train,validation,test}.jsonl ve
candidates_summary.json.
"""
import json

from bm25 import evidence_ids, load_experiment, rank
from dataset_analysis import OUTPUT

PARAGRAPHS = 10
SPLITS = ("train", "validation", "test")
DEST = OUTPUT / "rerank"


def bm25_setting():
    final = json.loads((OUTPUT / "bm25/selection.json").read_text(encoding="utf-8"))["final"]
    return final["variant"], final["k1"], final["b"]


def read(split):
    with open(DEST / f"candidates_{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def candidate_list(index, ranked):
    paragraphs = [key for key, _ in ranked if key[0] == "paragraph"][:PARAGRAPHS]
    keep = set(paragraphs) | {key for key, _ in ranked if key[0] == "image"}
    # Adaylar BM25 sırasıyla saklanır. Görsellerin metni başlık yazısıdır.
    return [{"type": kind, "id": uid, "text": index.texts[(kind, uid)] or "",
             "bm25": score, "bm25_rank": r}
            for r, ((kind, uid), score) in enumerate(ranked, 1) if (kind, uid) in keep]


def coverage(rows):
    hit = total = complete = answerable = 0
    for r in rows:
        gold = {tuple(g) for g in r["gold"]}
        if not gold:
            continue
        keys = {(c["type"], c["id"]) for c in r["candidates"]}
        hit += len(gold & keys)
        total += len(gold)
        complete += gold <= keys
        answerable += 1
    return {"evidence_recall": hit / total, "all_found": complete / answerable}


def main():
    setting = bm25_setting()
    DEST.mkdir(parents=True, exist_ok=True)
    summary = {"bm25": setting, "paragraphs": PARAGRAPHS}
    for split in SPLITS:
        questions, indices = load_experiment(split)
        rows = []
        for q in questions:
            index = indices[q["paper_id"]]
            row = {k: q.get(k) for k in ("qa_id", "paper_id", "qa_pair_type", "question", "answer_options")}
            row["candidates"] = candidate_list(index, rank(index, index.query(q["question"]), *setting))
            if split != "test":
                # Etiketler yalnızca ayar seçimi ve değerlendirmede kullanılır.
                row["gold"] = sorted([t, u] for t, u in evidence_ids(q))
                row["unanswerable"] = q["unanswerable"]
            rows.append(row)
        with open(DEST / f"candidates_{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        pairs = sum(len(r["candidates"]) for r in rows)
        summary[split] = {"questions": len(rows), "papers": len({r["paper_id"] for r in rows}),
                          "pairs": pairs, "pairs_per_question": pairs / len(rows)}
        if split != "test":
            summary[split].update(coverage(rows))
        print(split, summary[split])
    (DEST / "candidates_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
