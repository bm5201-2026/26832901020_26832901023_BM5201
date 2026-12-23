"""Aday listelerini hazır (eğitimsiz) reranker modelleriyle puanlar.

Çalıştırma: python src/rerank.py [--models ettin_17m ettin_32m] [--splits train validation test]

Önce python src/candidates.py çalıştırılmalıdır. GPU varsa kullanılır
(RTX 3050 Ti, 4 GB yeterli). Modeller eğitilmez, puanlar olduğu gibi kaydedilir.

Sorgu: soru metni. Çoktan seçmeli sorularda seçenekler soruya eklenir, çünkü
seçeneklerdeki sayı ve terimler kanıtta geçebilir.
Aday: paragraf metni veya görselin başlık yazısı.

Çıktı: outputs/rerank/scores_{model}_{ayrım}.jsonl (soru başına aday sırasıyla
puan listesi) ve outputs/rerank/timing.json. Var olan dosyalar atlanır.
"""
import argparse
import json
import time

from candidates import DEST, SPLITS, read

MODELS = {
    "minilm_l6": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "ettin_17m": "cross-encoder/ettin-reranker-17m-v1",
    "ettin_32m": "cross-encoder/ettin-reranker-32m-v1",
    "ettin_68m": "cross-encoder/ettin-reranker-68m-v1",
    "ettin_150m": "cross-encoder/ettin-reranker-150m-v1",
}


def query_text(row):
    text = row["question"]
    if row.get("answer_options"):
        text += " " + " ".join(f"{k}: {v}" for k, v in row["answer_options"].items())
    return text


def score_split(model, rows, batch_size):
    pairs = [(query_text(r), c["text"] or " ") for r in rows for c in r["candidates"]]
    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
    out, start = [], 0
    for r in rows:
        n = len(r["candidates"])
        out.append({"qa_id": r["qa_id"], "scores": [float(s) for s in scores[start:start + n]]})
        start += n
    assert start == len(pairs)
    return out, len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=1024)
    args = ap.parse_args()

    # GPU paketleri yalnızca puanlamada gerekir. rerank_eval.py MODELS için bu dosyayı içe aktarır.
    import torch
    from sentence_transformers import CrossEncoder

    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    print("Aygıt:", torch.cuda.get_device_name(0) if cuda else "CPU")
    timing_path = DEST / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
    data = {split: read(split) for split in args.splits}

    for name in args.models:
        todo = [s for s in args.splits if not (DEST / f"scores_{name}_{s}.jsonl").exists()]
        if not todo:
            print(f"{name}: tüm puanlar hazır")
            continue
        # bfloat16 yalnızca destekleyen GPU'larda (RTX 30 serisi destekler).
        kwargs = {"dtype": torch.bfloat16} if cuda and torch.cuda.is_bf16_supported() else {}
        model = CrossEncoder(MODELS[name], max_length=args.max_length, device=device, model_kwargs=kwargs)
        for split in todo:
            start = time.time()
            out, n_pairs = score_split(model, data[split], args.batch_size)
            seconds = time.time() - start
            with open(DEST / f"scores_{name}_{split}.jsonl", "w", encoding="utf-8") as f:
                for item in out:
                    f.write(json.dumps(item) + "\n")
            timing[f"{name}|{split}"] = {"pairs": n_pairs, "seconds": round(seconds, 1),
                                         "pairs_per_second": round(n_pairs / seconds, 1), "device": device}
            print(f"{name} {split}: {n_pairs} çift, {seconds:.0f} sn")
            timing_path.write_text(json.dumps(timing, indent=2), encoding="utf-8")
        del model
        if cuda:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
