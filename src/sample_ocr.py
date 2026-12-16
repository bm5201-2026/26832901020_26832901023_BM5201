"""Eğitim kümesinden sabit tohumla 50 görsel seçer."""
import csv
import json
from io import BytesIO
from pathlib import Path
from random import Random
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/sample50"


def prepare():
    splits = ROOT / "data/processed/splits"
    train = set(json.loads((splits / "train_paper_ids.json").read_bytes()))
    validation = set(json.loads((splits / "validation_paper_ids.json").read_bytes()))
    with (ROOT / "outputs/tables/image_metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if train & validation or {r["paper"] for r in rows} != train:
        raise ValueError("Eğitim kümesi ve görüntü listesi uyuşmuyor.")
    rng = Random(42)
    selected = []
    for kind, count in [("Tablo", 29), ("Şekil", 21)]:
        pool = sorted((r for r in rows if r["kind"] == kind), key=lambda r: (r["paper"], r["file"]))
        selected.extend(rng.sample(pool, count))
    rng.shuffle(selected)
    if len({r["file"] for r in selected}) != 50:
        raise ValueError("Tekrarlanan dosya adı.")
    SAMPLE.mkdir(parents=True, exist_ok=True)
    with ZipFile(ROOT / "data/raw/train/images.zip") as archive:
        for row in selected:
            name = row["file"]
            if Path(name).name != name:
                raise ValueError(name)
            data = archive.read(f"images/{row['paper']}/{name}")
            with Image.open(BytesIO(data)) as img:
                img.load()
                if img.size != (int(row["width"]), int(row["height"])):
                    raise ValueError(name)
            (SAMPLE / name).write_bytes(data)
    with (SAMPLE / "sample_manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    print(len(selected), len({r["paper"] for r in selected}))


if __name__ == "__main__":
    prepare()
