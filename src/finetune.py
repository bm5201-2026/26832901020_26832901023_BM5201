"""Ettin ince ayarı. PyCharm'da doğrudan çalıştırılabilir. İnternet gerekmez."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import argparse
import gc
import json
import math
import random
import shutil

import pandas as pd
import torch
from sentence_transformers import CrossEncoder
from transformers import get_linear_schedule_with_warmup

from candidates import DEST, read
from rerank import MODELS, query_text, score_split
from rerank_eval import attach, per_question, tune, predictions, official, paired_bootstrap
from bm25 import load_experiment

# Küçük bellekli cihazlarda 16 örneğin gradyanını birkaç adımda topluyoruz.
SETTINGS = {"ettin_17m": (8, 2e-5), "ettin_150m": (2, 1e-5)}
ROOT = DEST.parent / "finetune"
SEED = 42


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def split_train(rows):
    # Aynı makalenin soruları eğitim ve geliştirme arasında bölünmez.
    papers = sorted({r["paper_id"] for r in rows})
    dev = set(random.Random(SEED).sample(papers, round(len(papers) * .2)))
    return ([r for r in rows if r["paper_id"] not in dev],
            [r for r in rows if r["paper_id"] in dev])


def examples(rows, epoch):
    rng = random.Random(SEED + epoch)
    pairs = []
    for r in rows:
        gold = set(map(tuple, r["gold"]))
        pos, neg = [], []
        for c in sorted(r["candidates"], key=lambda x: x["bm25_rank"]):
            group = pos if (c["type"], c["id"]) in gold else neg
            group.append((query_text(r), c["text"] or " "))
        if gold and not pos:
            continue  # Aday havuzundaki eksiklik, cevapsız soru anlamına gelmez.
        # İlk üç yanlış aday zor örnektir. Dördüncüyü her turda yeniden seçiyoruz.
        chosen = neg[:3] + rng.sample(neg[3:], min(1, len(neg[3:]))) if gold else neg[:2]
        pairs.extend((x, 1.) for x in pos)
        pairs.extend((x, 0.) for x in chosen)
    rng.shuffle(pairs)
    return pairs


def train_epoch(model, pairs, batch, optimizer, schedule, device):
    model.train()
    total = 0.
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="sum")
    for start in range(0, len(pairs), 16):
        group = pairs[start:start + 16]
        optimizer.zero_grad(set_to_none=True)
        for i in range(0, len(group), batch):
            texts, labels = zip(*group[i:i + batch])
            features = model.preprocess(list(texts))
            features = {k: v.to(device) if torch.is_tensor(v) else v for k, v in features.items()}
            logits = model(features)["scores"].flatten()
            loss = loss_fn(logits.float(), torch.tensor(labels, device=device))
            # Son grup 16'dan küçük olabilir. Gerçek grup boyuyla ortalama alıyoruz.
            (loss / len(group)).backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if start % 400 == 0:
            print(f"  {start + len(group)}/{len(pairs)} çift", flush=True)
    optimizer.zero_grad(set_to_none=True)
    return total / len(pairs)


def score(model, rows, batch):
    model.eval()
    results, _ = score_split(model, rows, batch)
    scores = {r["qa_id"]: r["scores"] for r in results}
    for r in rows:
        values = scores[r["qa_id"]]
        if len(values) != len(r["candidates"]) or not all(map(math.isfinite, values)):
            raise ValueError(f"Geçersiz skor: {r['qa_id']}")
    return scores


def fit(model, train, dev, folder, batch, lr, args):
    # Epoch seçerken BM25 katkısını kapatıp seçim kuralını sabit tutuyoruz.
    def metric(scores):
        return float(per_question(dev, scores, 0., "image_first").f1.mean())

    base = score(model, dev, batch)
    history = [dict(epoch=0, loss=None, dev_f1=metric(base))]
    best_epoch, best_f1 = 0, -1.
    steps = math.ceil(len(examples(train, 1)) / 16) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01, foreach=False)
    schedule = get_linear_schedule_with_warmup(opt, round(.1 * steps), steps)
    print("Hazır model geliştirme F1:", history[0]["dev_f1"])
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, examples(train, epoch), batch, opt, schedule, args.device)
        scores = score(model, dev, batch)
        value = metric(scores)
        history.append(dict(epoch=epoch, loss=loss, dev_f1=value))
        pd.DataFrame(history).to_csv(folder / "epochs.csv", index=False)
        print(f"Epoch {epoch}: kayıp={loss:.4f}, geliştirme F1={value:.5f}", flush=True)
        if value > best_f1 + 1e-10:
            # Önce geçici dosyaya yazmak yarım bir kaydın eski ağırlıkları bozmasını önler.
            if shutil.disk_usage(folder).free < 3 * 2**30:
                raise RuntimeError("Diskte 3 GiB'dan az boş yer var.")
            tmp = folder / "best.tmp"
            torch.save(model.state_dict(), tmp)
            tmp.replace(folder / "best.pt")
            best_epoch, best_f1, best_scores = epoch, value, scores
        elif epoch - best_epoch >= args.patience:
            break
    return base, best_scores, best_epoch, best_f1, history[0]["dev_f1"]


def run(name, args, train, dev, folder):
    torch.manual_seed(SEED)
    batch, lr = SETTINGS[name]
    model = CrossEncoder(MODELS[name], device=args.device, max_length=1024, local_files_only=True)
    if not isinstance(model.activation_fn, torch.nn.Identity):
        raise ValueError("BCE için ham skor üreten Ettin modeli gerekir.")
    before, after, epoch, best, baseline = fit(model, train, dev, folder, batch, lr, args)
    gc.collect()
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True, map_location="cpu"))
    # Hazır ve ince ayarlı modeli aynı 42 makalede ayarlayarak karşılaştırıyoruz.
    choices = {}
    for stage, scores in [("hazir", before), ("ince", after)]:
        grid, choices[stage] = tune(dev, scores, name)
        grid.rename(columns={"train_f1": "dev_f1"}).to_csv(folder / f"{stage}_grid.csv", index=False)
        for choice in choices[stage].values():
            choice["dev_f1"] = choice.pop("train_f1")
    write_json(folder / "selection.json", dict(model=name, best_epoch=epoch, dev_f1=best,
               baseline_dev_f1=baseline, lr=lr, batch=batch, device=args.device,
               epochs_limit=args.epochs, patience=args.patience, choices=choices))
    # Ayarlar kilitlendikten sonra dış doğrulama ve etiketsiz test açılır.
    val = read("validation")
    questions, indices = load_experiment("validation")
    rows, details = [], {}
    for split, data in [("validation", val), ("test", read("test"))]:
        if {r["paper_id"] for r in data} & {r["paper_id"] for r in train + dev}:
            raise ValueError("Makale ayrımları çakışıyor.")
        current = score(model, data, batch)
        write_json(folder / f"{split}_scores.json", current)
        original = attach(data, name, split)
        for stage, scores in [("hazir", original), ("ince", current)]:
            for mode, params in choices[stage].items():
                tag = f"{stage}_{mode}"
                w, rule = params["w"], params["rule"]
                frame = predictions(data, scores, w, rule)
                frame.to_csv(folder / f"{split}_{tag}.csv", index=False)
                if split == "validation":
                    details[tag] = per_question(data, scores, w, rule)
                    metrics = official(frame, questions, indices)
                    rows.append(dict(model=name, stage=stage, mode=mode, w=w, rule=rule,
                        dev_f1=params["dev_f1"], macro_f1=metrics["retrieval_answerable.macro_f1"],
                        unanswerable_acc=metrics["retrieval_unanswerable.accuracy"],
                        **{t: metrics[f"retrieval_qa_type.{t}.macro_f1"]
                           for t in ("infinite", "finite_binary", "finite_non_binary")}))
    write_json(folder / "bootstrap.json", {mode: paired_bootstrap(details["ince_"+mode],
               details["hazir_"+mode]) for mode in ("model", "birlesik")})
    pd.DataFrame(rows).to_csv(folder / "validation.csv", index=False)
    # Cevaplanabilirlik için doğru etiketleri kullanmadan üretilen ham skorlar.
    write_json(folder / "dev_scores.json", {"hazir": before, "ince": after})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.patience) < 1:
        parser.error("Epoch ve sabır pozitif olmalı.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Bu ortamda CUDA kullanılamıyor. CPU için --device cpu kullanın.")
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    train, dev = split_train(read("train"))
    ROOT.mkdir(exist_ok=True)
    write_json(ROOT / "split.json", {s: sorted({r["paper_id"] for r in data})
               for s, data in [("train", train), ("dev", dev)]})
    all_rows = []
    for name in args.models:
        folder = ROOT / name
        folder.mkdir(exist_ok=True)
        for split in ("validation", "test"):
            attach(read(split), name, split)
        if shutil.disk_usage(folder).free < 4 * 2**30:
            raise RuntimeError("Eğitim öncesi en az 4 GiB boş yer gerekiyor.")
        print(name, args.device, len(train), len(dev), flush=True)
        all_rows.extend(run(name, args, train, dev, folder))
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
    result = pd.DataFrame(all_rows)
    result.to_csv(ROOT / "comparison.csv", index=False)
    print(result.to_string(index=False))
    from answerability import evaluate
    evaluate(ROOT, result, dev)


if __name__ == "__main__":
    main()
