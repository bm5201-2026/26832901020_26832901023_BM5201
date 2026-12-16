"""PyCharm konsolunda makale içi kanıt araması."""
import json

from bm25_baseline import DEST, build_index, rank
from dataset_analysis import iter_paragraphs, load_split


def main():
    pid = input("Makale kimliği [1410.0286v1]: ").strip() or "1410.0286v1"
    for split in ("train", "validation", "test"):
        questions, papers = load_split(split)
        if pid in papers:
            break
    else:
        print("Bu kimlik yerel veri kümesinde bulunamadı.")
        return
    paper = papers[pid]
    index = build_index(paper)
    texts = {("paragraph", p["id"]): p["paragraph"]
             for p in iter_paragraphs(paper["text"]["sections"])}
    texts.update({("image", i["image_id"]): i["caption"] for i in paper["images"]})
    examples = [q for q in questions if q["paper_id"] == pid]
    print(f"{split} | {len(index)} aday")
    for n, q in enumerate(examples, 1):
        print(f"{n}. {q['question']}")

    while True:
        query = input("Soru numarası veya İngilizce soru (çıkış için Enter): ").strip()
        if not query:
            return
        if query.isdecimal():
            if not 1 <= int(query) <= len(examples):
                print("Listeden bir numara seçin.")
                continue
            query = examples[int(query) - 1]["question"]
        limit = input("Kaç sonuç gösterilsin? [10]: ").strip() or "10"
        if not limit.isdecimal() or int(limit) < 1:
            print("Pozitif bir sayı girin.")
            continue
        ranked = rank(index, query)
        results = [{"rank": n, "type": key[0], "id": key[1], "score": score,
                    "text": texts[key]} for n, (key, score) in enumerate(ranked, 1)]
        record = {"paper_id": pid, "split": split, "question": query, "results": results}
        example = next((q for q in examples if q["question"] == query), None)
        if example and split != "test":
            gold = {(t, uid) for t in ("image", "paragraph") for uid in example[t + "_ids"]}
            record["gold_ranks"] = [n for n, (key, _) in enumerate(ranked, 1) if key in gold]
            if gold:
                print("Etiketli kanıtların sıraları:", record["gold_ranks"])
            else:
                print("Bu soruda kanıt beklenmiyor. BM25 yine de adayları sıralar.")
        for item in results[:int(limit)]:
            label = "Paragraf" if item["type"] == "paragraph" else "Görsel açıklaması"
            mark = " [doğru kanıt]" if item["rank"] in record.get("gold_ranks", []) else ""
            print(f"\n{item['rank']}. {label} | {item['id']} | BM25 {item['score']:.3f}{mark}")
            print(item["text"])
        DEST.mkdir(parents=True, exist_ok=True)
        with (DEST / "demo.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print("Tüm adaylar outputs/bm25/demo.jsonl dosyasına eklendi.")


if __name__ == "__main__":
    main()
