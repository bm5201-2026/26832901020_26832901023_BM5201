"""Makale içi BM25 sıralaması ve kanıt seçimi.

Tüm BM25 türlerini aynı tokenizasyon, aday kümesi ve eşitlik kuralıyla
kendimiz hesaplıyoruz. rank_bm25 0.2.2 yalnızca bm25_experiments.py içindeki
eşdeğerlik kontrolünde kullanılıyor. Kütüphanede BM25Plus'ın δ terimi her
adaya eklendiği için sıralamayı değiştirmiyor, BM25L'de ise terim frekansı
fazladan bir kez çarpılıyor. Bu iki türün düzeltilmiş halleri aşağıdadır.
"""
import json
import math
import re
from collections import Counter

import numpy as np

from dataset_analysis import SPLIT_DIR, iter_paragraphs, load_split

# Türler: kendi BM25 (Lucene IDF), Okapi (rank_bm25 ile aynı IDF tabanı),
# rank_bm25 BM25Plus (eski baseline), Lv ve Zhai BM25+ ve düzeltilmiş BM25L.
VARIANTS = ("bm25_lucene", "okapi", "bm25plus_lib", "bm25plus", "bm25l")
LABELS = {"bm25_lucene": "Kendi BM25 (Lucene IDF)", "okapi": "BM25Okapi",
          "bm25plus_lib": "rank_bm25 BM25Plus", "bm25plus": "BM25+ (Lv ve Zhai)",
          "bm25l": "BM25L (düzeltilmiş)"}
RULES = ("top2", "image_first")
RULE_LABELS = {"top2": "İlk iki aday", "image_first": "En iyi görsel + kalan en iyi aday"}
DEFAULT = (1.5, 0.75)
DELTA = {"bm25plus_lib": 1.0, "bm25plus": 1.0, "bm25l": 0.5}  # Kütüphane varsayılanları
OKAPI_EPSILON = 0.25


def tokens(text):
    # Büyük-küçük harf farkını kaldırıp metni harf ve rakam dizilerine ayırıyoruz.
    return re.findall(r"[^\W_]+", (text or "").casefold())


def candidates(paper):
    # Aday kümesi önceki deneyle aynı. Tür ve kimlik birlikte anahtardır.
    texts = {("paragraph", p["id"]): p["paragraph"]
             for p in iter_paragraphs(paper["text"]["sections"])}
    texts.update({("image", i["image_id"]): i["caption"] for i in paper["images"]})
    return texts


class PaperIndex:
    """Bir makalenin adayları için terim sayımları. Parametreden bağımsızdır."""

    def __init__(self, paper):
        texts = candidates(paper)
        self.keys = list(texts)
        self.texts = texts
        self.tfs = [Counter(tokens(texts[k])) for k in self.keys]
        self.n = len(self.keys)
        self.doc_len = np.array([sum(tf.values()) for tf in self.tfs], float)
        self.avgdl = self.doc_len.mean()
        # Metni sözcüğe ayrılmayan adaylarda b=1 iken 0/0 oluşur. Yalnızca
        # paydadaki uzunluğu 1 alıyoruz. Ortalama uzunluk değişmiyor.
        self.len_den = np.where(self.doc_len == 0, 1.0, self.doc_len)
        self.df = Counter(w for tf in self.tfs for w in tf)
        raw = {w: math.log(self.n - f + .5) - math.log(f + .5) for w, f in self.df.items()}
        floor = OKAPI_EPSILON * sum(raw.values()) / len(raw) if raw else 0.0
        self.okapi_idf = {w: (v if v >= 0 else floor) for w, v in raw.items()}

    def query(self, question):
        # Her sorgu birimini bir kez kullanıyoruz (önceki deneyle aynı).
        terms = sorted(set(tokens(question)))
        tf = np.array([[d.get(t, 0) for t in terms] for d in self.tfs], float)
        df = np.array([self.df.get(t, 0) for t in terms], float)
        return terms, tf.reshape(self.n, len(terms)), df


def scores(index, query, variant, k1, b):
    terms, tf, df = query
    n, seen = index.n, df > 0
    norm = (1 - b + b * index.len_den / index.avgdl)[:, None]
    saturation = tf * (k1 + 1) / (tf + k1 * norm)
    if variant == "bm25_lucene":
        idf = np.where(seen, np.log1p((n - df + .5) / (df + .5)), 0.0)
        return (saturation * idf).sum(1)
    if variant == "okapi":
        idf = np.array([index.okapi_idf.get(t, 0.0) for t in terms])
        return (saturation * idf).sum(1)
    if variant in ("bm25plus_lib", "bm25plus"):
        idf = np.where(seen, np.log((n + 1) / np.maximum(df, 1)), 0.0)
        delta = DELTA[variant]
        if variant == "bm25plus_lib":
            # rank_bm25: δ terim adayda geçmese de eklenir, sıralamayı değiştirmez.
            return ((delta + saturation) * idf).sum(1)
        # Lv ve Zhai: δ yalnızca terim adayda geçiyorsa eklenir.
        return (np.where(tf > 0, saturation + delta, 0.0) * idf).sum(1)
    if variant == "bm25l":
        idf = np.where(seen, np.log(n + 1) - np.log(df + .5), 0.0)
        ctd, delta = tf / norm, DELTA[variant]
        part = (k1 + 1) * (ctd + delta) / (k1 + ctd + delta)
        return (np.where(tf > 0, part, 0.0) * idf).sum(1)
    raise ValueError(f"Bilinmeyen BM25 türü: {variant}")


def rank(index, query, variant, k1, b):
    # Eşit puanlarda aday türü ve kimliği sıralamayı belirler. Kayan nokta
    # toplama sırasının eşitlikleri bozmaması için puanları yuvarlıyoruz.
    s = np.round(scores(index, query, variant, k1, b), 9)
    order = sorted(range(index.n), key=lambda i: (-s[i], index.keys[i]))
    return [(index.keys[i], float(s[i])) for i in order]


def select(ranked_keys, rule):
    """Sıralamadan döndürülecek iki kanıtı seçer."""
    if rule == "top2":
        return ranked_keys[:2]
    if rule == "image_first":
        # Eğitimde kanıtı olan her soruda en az bir görsel var.
        image = next((k for k in ranked_keys if k[0] == "image"), None)
        if image is None:
            return ranked_keys[:2]
        return [image, next(k for k in ranked_keys if k != image)]
    raise ValueError(f"Bilinmeyen seçim kuralı: {rule}")


def evidence_ids(q):
    # Etiketler yalnızca değerlendirmede kullanılır.
    gold = {(t, uid) for t in ("image", "paragraph") for uid in q[t + "_ids"]}
    if bool(gold) == q["unanswerable"]:
        raise ValueError(q["qa_id"])
    return gold


def load_experiment(split):
    # Aynı makalenin eğitim ve doğrulamada yer almasını önlüyoruz.
    questions, papers = load_split(split)
    if split in ("train", "validation"):
        saved = set(json.loads((SPLIT_DIR / f"{split}_paper_ids.json").read_bytes()))
        other = "train" if split == "validation" else "validation"
        other_ids = set(json.loads((SPLIT_DIR / f"{other}_paper_ids.json").read_bytes()))
        if saved != set(papers) or saved & other_ids:
            raise ValueError("Makale ayrımını kontrol edin.")
    return questions, {pid: PaperIndex(paper) for pid, paper in papers.items()}


CUTOFFS = (1, 2, 3, 5, 10, 20)


def ranking_metrics(ranked_keys, gold):
    # Boş kanıt kümesi için sıralama ölçüleri tanımsızdır.
    positions = [r for r, key in enumerate(ranked_keys, 1) if key in gold]
    if len(positions) != len(gold):
        raise ValueError("Bazı kanıtlar adaylar arasında yok.")
    result = {"mrr": 1 / positions[0]}
    for k in CUTOFFS:
        hits = sum(r <= k for r in positions)
        result[f"recall@{k}"] = hits / len(gold)
        result[f"all_found@{k}"] = int(hits == len(gold))
    return result


def selection_metrics(selected, gold):
    # Resmî puanlayıcıdaki soru başına F1 ile aynı: seçilenler aday havuzundan.
    hits = len(set(selected) & gold)
    result = {"f1": 2 * hits / (len(selected) + len(gold)),
              "images_selected": sum(k[0] == "image" for k in selected)}
    for kind, name in (("image", "image"), ("paragraph", "paragraph")):
        relevant = [k for k in gold if k[0] == kind]
        result[f"{name}_recall"] = (sum(k in selected for k in relevant) / len(relevant)
                                    if relevant else np.nan)
    return result
