# SciVQA 2027 | Eğitim verisinin keşifsel analizi
# Kaynak: katebor/SciVQA-2027 @ 3a037ae893ecb5013a2bd1966554b11a8c615a02
import json
from random import Random
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RAW = next(p / "data/raw" for p in (start, *start.parents)
           if (p / "data/raw/train/images.zip").is_file())


# %%
SPLIT_DIR = RAW.parent / "processed" / "splits"
OUTPUT = RAW.parents[1] / "outputs"


def save_table(frame, name):
    folder = OUTPUT / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / f"{name}.csv", encoding="utf-8-sig", index=False)


def save_figure(fig, name):
    path = OUTPUT / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def read_questions(folder):
    (main_file,) = folder.glob(f"{folder.name}_main_data_*.json")
    return json.loads(main_file.read_bytes())


def partitions():
    # Seed ve sıralı kimlikler aynı ayrımı yeniden üretir.
    rows = read_questions(RAW / "train")
    ids = sorted({row["paper_id"] for row in rows})
    validation = set(Random(42).sample(ids, round(len(ids) * 0.2)))
    return {"train": set(ids) - validation, "validation": validation}


def save_partitions():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, ids in partitions().items():
        path = SPLIT_DIR / f"{name}_paper_ids.json"
        path.write_text(json.dumps(sorted(ids), indent=2) + "\n", encoding="utf-8")


def source_folder(split):
    if split not in ("train", "validation", "full_train", "test"):
        raise ValueError(f"Unknown split: {split}")
    return RAW / ("test" if split == "test" else "train")


def load_split(split):
    """Tüm eğitim verisine erişmek için full_train kullanılır."""
    folder = source_folder(split)
    questions = read_questions(folder)
    selected = partitions().get(split) if split in ("train", "validation") else None
    if selected is not None:
        questions = [q for q in questions if q["paper_id"] in selected]
    papers = {p.stem: json.loads(p.read_bytes())
              for p in (folder / "context").glob("*.json")
              if selected is None or p.stem in selected}
    if set(papers) != {q["paper_id"] for q in questions}:
        raise ValueError(f"{split}: questions and context files disagree")
    if len({q["qa_id"] for q in questions}) != len(questions):
        raise ValueError(f"{split}: duplicate question IDs")
    return questions, papers


def image_paths(split):
    selected = partitions().get(split) if split in ("train", "validation") else None
    with ZipFile(source_folder(split) / "images.zip") as archive:
        return sorted(name for name in archive.namelist()
                      if name.startswith("images/") and name.lower().endswith(".png")
                      and not Path(name).name.startswith("._")
                      and (selected is None or name.split("/")[1] in selected))


# %%
def iter_paragraphs(sections):
    for section in sections:
        yield from section["content"]
        yield from iter_paragraphs(section.get("subsections") or [])


def summarize(split):
    questions, papers = load_split(split)
    paths = image_paths(split)
    expected = {f"images/{pid}/{img['image_file']}"
                for pid, paper in papers.items() for img in paper["images"]}
    print(f"{split}: {len(papers)} makale, {len(questions)} soru, {len(paths)} PNG")
    print("Makale başına soru sayısı ve makale adedi:", Counter(Counter(q["paper_id"] for q in questions).values()))
    print("Eksik PNG:", len(expected.difference(paths)),
          "Fazla PNG:", len(set(paths) - expected))
    if split != "test":
        print("Cevaplanamayan soru:", sum(q["unanswerable"] for q in questions))
        missing = Counter()
        for q in questions:
            paper = papers[q["paper_id"]]
            images = {img["image_id"] for img in paper["images"]}
            paragraphs = {p["id"] for p in iter_paragraphs(paper["text"]["sections"])}
            missing["images"] += len(set(q["image_ids"]) - images)
            missing["paragraphs"] += len(set(q["paragraph_ids"]) - paragraphs)
        print("Eşleşmeyen kanıtlar:", dict(missing))
    return {"Küme": split, "Makale": len(papers), "Soru": len(questions), "PNG": len(paths)}


# %%
if __name__ == "__main__":
    if not SPLIT_DIR.exists():
        save_partitions()
    import pandas as pd
    summary = [summarize(s) for s in ("train", "validation", "test")]
    save_table(pd.DataFrame(summary), "dataset_summary")


# %%
def draw_counts(ax, counts, title):
    bars = ax.barh(list(counts), list(counts.values()), color="#14776f")
    ax.bar_label(bars, padding=4)
    ax.set_xlim(0, max(counts.values()) * 1.25)
    ax.set_title(title, loc="left", weight="bold")
    ax.set_xlabel("Soru sayısı")
    ax.spines[["top", "right"]].set_visible(False)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    questions, papers = load_split("train")
    types = {"infinite": "Açık uçlu", "finite binary": "Evet / hayır",
             "finite non-binary": "Çoktan seçmeli"}
    evidence = {"image": "Yalnızca görsel", "image and text": "Görsel ve metin",
                None: "Kanıt yok"}
    rows = pd.DataFrame([{
        "type": types[q["qa_pair_type"]],
        "evidence": evidence[q["evidence_type"]],
        "answerable": not q["unanswerable"],
        "words": len(q["question"].split()),
        "images": len(set(q["image_ids"])),
        "paragraphs": len(set(q["paragraph_ids"]))
    } for q in questions])
    rows["total"] = rows.images + rows.paragraphs
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    draw_counts(axes[0, 0], Counter(rows.type), "Soru türü")
    draw_counts(axes[0, 1], Counter(rows.evidence), "Kanıt türü")
    draw_counts(axes[1, 0], Counter(rows.answerable.map(
        {True: "Cevaplanabilir", False: "Cevaplanamaz"})), "Cevaplanabilirlik")
    draw_counts(axes[1, 1], {str(k): v for k, v in sorted(Counter(rows.total).items())},
                "Soru başına toplam kanıt")
    save_figure(fig, "question_distribution")
    save_table(rows.groupby(["type", "evidence", "images", "paragraphs"]).size()
               .reset_index(name="count"), "question_statistics")
    print(pd.crosstab(rows.images.rename("Görsel sayısı"),
                      rows.paragraphs.rename("Paragraf sayısı")).to_string())


# %%
if __name__ == "__main__":
    gold = {(q["paper_id"], pid) for q in questions for pid in q["paragraph_ids"]}
    texts = pd.DataFrame([
        (pid, p["id"], " ".join(p["paragraph"].split()))
        for pid, paper in papers.items()
        for p in iter_paragraphs(paper["text"]["sections"])
    ], columns=["paper", "id", "text"])
    texts["normalized"] = texts.text.str.casefold()
    texts["words"] = texts.text.str.split().str.len()
    copies = texts.duplicated(["paper", "normalized"]) & texts.words.gt(0)
    candidates = set(zip(texts.paper, texts.id))
    print("Paragraf kaydı:", len(texts), "| Boş:", texts.words.eq(0).sum(),
          "| Makale içi tekrar:", copies.sum())
    print(f"En az bir soruda kanıt olan paragraf: {len(gold)} / {len(candidates)} "
          f"(%{100 * len(gold) / len(candidates):.2f})")

    metrics = {"Makale başına paragraf": texts.groupby("paper").size(),
               "Soru uzunluğu (sözcük)": rows.words,
               "Paragraf uzunluğu (sözcük)": texts.words}
    stats = pd.DataFrame({k: v.describe(percentiles=[.5, .95]) for k, v in metrics.items()})
    stats.index = ["Adet", "Ortalama", "Standart sapma", "En az", "Medyan", "%95", "En çok"]
    print(stats.round(2).to_string())
    save_table(stats.rename_axis("Ölçü").reset_index(), "text_statistics")
    save_table(pd.DataFrame([{"Paragraf": len(texts), "Boş": texts.words.eq(0).sum(),
                              "Tekrar": copies.sum(), "Kanıt": len(gold)}]), "paragraph_quality")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, (label, values) in zip(axes, metrics.items()):
        bins = 30
        if values is texts.words:
            import numpy as np
            bins = np.geomspace(1, values.max(), 32)
            ax.set_xscale("log")
            label += "\n(logaritmik ölçek)"
        ax.hist(values, bins=bins, color="#345d91", edgecolor="white")
        ax.axvline(values.median(), color="#b94316", label="Medyan", ls="--")
        ax.set_xlabel(label)
        ax.set_ylabel("Frekans")
        ax.legend()
    save_figure(fig, "text_lengths")


# %%
if __name__ == "__main__":
    from PIL import Image

    records = []
    with ZipFile(RAW / "train/images.zip") as archive:
        for pid, paper in papers.items():
            for item in paper["images"]:
                name = item["image_file"]
                kind = "Tablo" if "Table" in name else "Şekil" if "Figure" in name else "Diğer"
                with archive.open(f"images/{pid}/{name}") as stream, Image.open(stream) as img:
                    records.append((pid, name, kind, img.width, img.height,
                                    len((item.get("caption") or "").split())))
    visuals = pd.DataFrame(records, columns=["paper", "file", "kind", "width", "height", "caption_words"])
    save_table(visuals, "image_metadata")
    print("Türlere göre görsel sayısı ve medyan değerler")
    print(visuals.groupby("kind").agg(
        adet=("file", "size"), genişlik=("width", "median"),
        yükseklik=("height", "median"), açıklama_sözcük=("caption_words", "median")).to_string())
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for kind, group in visuals.groupby("kind"):
        axes[0].scatter(group.width, group.height, s=7, alpha=.45, label=kind)
        axes[1].hist(group.caption_words, bins=30, alpha=.6, label=kind)
    axes[0].set(xlabel="Genişlik (piksel)", ylabel="Yükseklik (piksel)")
    axes[0].legend()
    axes[1].set(xlabel="Görsel açıklaması (sözcük)", ylabel="Görsel sayısı")
    axes[1].legend()
    axes[2].hist(visuals.groupby("paper").size(), bins=20, color="#14776f")
    axes[2].set(xlabel="Makale başına görsel", ylabel="Makale sayısı")
    save_figure(fig, "image_distribution")
