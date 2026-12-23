
import json

from bm25 import DEFAULT, LABELS, PaperIndex, evidence_ids, rank
from dataset_analysis import OUTPUT, load_split

DEST = OUTPUT / "bm25"


def setting():
    # Eğitimde seçilen ayar varsa onu, yoksa varsayılan BM25Plus ayarını kullanır.
    path = DEST / "selection.json"
    if path.is_file():
        final = json.loads(path.read_text(encoding="utf-8"))["final"]
        return final["variant"], final["k1"], final["b"]
    return ("bm25plus_lib", *DEFAULT)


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
    index = PaperIndex(paper)
    texts = index.texts
    variant, k1, b = setting()
    print(f"{LABELS[variant]} | k1={k1} b={b}")
    examples = [q for q in questions if q["paper_id"] == pid]
    print(f"{split} | {len(texts)} aday")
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
        ranked = rank(index, index.query(query), variant, k1, b)
        results = [{"rank": n, "type": key[0], "id": key[1], "score": score,
                    "text": texts[key]} for n, (key, score) in enumerate(ranked, 1)]
        record = {"paper_id": pid, "split": split, "question": query, "results": results}
        example = next((q for q in examples if q["question"] == query), None)
        if example and split != "test":
            gold = evidence_ids(example)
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
