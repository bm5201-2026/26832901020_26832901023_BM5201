# %% [markdown]
# # SciVQA 2027 - Evidence Retrieval
# Inspect the official train and test splits without extracting the archives.
# Source: katebor/SciVQA-2027 @ 3a037ae893ecb5013a2bd1966554b11a8c615a02

# %%
import json
from random import Random
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RAW = next(p / "data/raw" for p in (start, *start.parents)
           if (p / "data/raw/train/images.zip").is_file())


# %% [markdown]
# ## Load questions and paper-level candidates
# Use all candidates in context, keeping training labels separate from retrieval inputs.

# %%
SPLIT_DIR = RAW.parent / "processed" / "splits"


def read_questions(folder):
    (main_file,) = folder.glob(f"{folder.name}_main_data_*.json")
    return json.loads(main_file.read_bytes())


def partitions():
    # Hold out entire papers, independently of the order of the input records.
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
    """Use full_train only when the original 263-paper set is needed."""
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


# %% [markdown]
# ## Check candidate coverage and training annotations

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
    print(f"{split}: {len(papers)} papers, {len(questions)} questions, {len(paths)} PNGs")
    print("Questions per paper:", Counter(Counter(q["paper_id"] for q in questions).values()))
    print("Missing PNGs:", len(expected.difference(paths)),
          "Extra PNGs:", len(set(paths) - expected))
    if split != "test":
        print("Unanswerable:", sum(q["unanswerable"] for q in questions))
        missing = Counter()
        for q in questions:
            paper = papers[q["paper_id"]]
            images = {img["image_id"] for img in paper["images"]}
            paragraphs = {p["id"] for p in iter_paragraphs(paper["text"]["sections"])}
            missing["images"] += len(set(q["image_ids"]) - images)
            missing["paragraphs"] += len(set(q["paragraph_ids"]) - paragraphs)
        print("Unmatched evidence references:", dict(missing))


# %%
if __name__ == "__main__":
    save_partitions()
    for split_name in ("train", "validation", "test"):
        summarize(split_name)
