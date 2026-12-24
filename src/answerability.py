"""Cevapsız sorular için karar. Sadece geliştirme verisinde yöntem seçer."""
import json
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from rerank_eval import attach, official, predictions
from bm25 import load_experiment
from candidates import read


def features(rows, scores):
    # Soru içi min-max normalizasyonu en yüksek skoru hep 1 yapardı.
    # Bu nedenle karar özelliklerinde ham model puanlarını kullanıyoruz.
    X = []
    for r in rows:
        s = np.asarray(scores[r["qa_id"]])
        order = np.argsort(-s)
        a, b, c = s[order[:3]]
        words = re.findall(r"\w+", r["question"].lower())
        text = " ".join(r["candidates"][i]["text"] for i in order[:2])
        matched = set(words) & set(re.findall(r"\w+", text.lower()))
        X.append([a, b, b-c, s.mean(), s.std(), len(words), len(matched)/max(1, len(set(words)))])
    return np.array(X)


def decide(frame, keep):
    result = frame.copy()
    result.loc[~keep, "evidence_ids"] = "[]"
    return result


def evaluate(root, result, dev):
    # Model ve ağırlık için sadece geliştirme F1'i kullanılır.
    choice = result[result["mode"] == "birlesik"].sort_values("dev_f1", ascending=False).iloc[0]
    name, stage = choice.model, choice.stage
    folder = root / name
    scores = json.loads((folder / "dev_scores.json").read_text(encoding="utf8"))[stage]
    x = features(dev, scores)
    y = np.array([bool(r["gold"]) for r in dev])
    groups = [r["paper_id"] for r in dev]
    methods = {
        "lojistik": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")),
        "orman": RandomForestClassifier(n_estimators=100, min_samples_leaf=3,
                                        class_weight="balanced", random_state=42)}
    # Her tahmin, o makaleyi görmeyen bir sınıflandırıcıdan gelir.
    # Bu iç karşılaştırma, bağımsız bir test sonucu değildir.
    values = {"esik": x[:, 0]}
    for key, clf in methods.items():
        values[key] = cross_val_predict(clf, x, y, groups=groups, cv=GroupKFold(5),
                                        method="predict_proba")[:, 1]
        clf.fit(x, y)
    grid = []
    for method, v in values.items():
        for cut in np.append(np.unique(v), np.nextafter(max(v), np.inf)):
            keep = v >= cut
            grid.append(dict(method=method, threshold=float(cut),
                        balanced_accuracy=(keep[y].mean() + (~keep[~y]).mean()) / 2))
    grid = pd.DataFrame(grid)
    grid.to_csv(root / "decision_dev.csv", index=False)
    best = grid.sort_values("balanced_accuracy", ascending=False, kind="stable").drop_duplicates("method")
    winner = best.iloc[0].method
    (root / "decision.json").write_text(json.dumps(dict(model=name, stage=stage,
        w=float(choice.w), rule=choice.rule, method=winner, threshold=float(best.iloc[0].threshold)),
        indent=2), encoding="utf8")
    questions, indices = load_experiment("validation")
    table = []
    for split in ("validation", "test"):
        data = read(split)
        scores = (attach(data, name, split) if stage == "hazir" else
                  json.loads((folder / f"{split}_scores.json").read_text(encoding="utf8")))
        X = features(data, scores)
        frame = predictions(data, scores, choice.w, choice.rule)
        masks = {"sabit": np.ones(len(data), dtype=bool)}
        for row in best.itertuples():
            prob = X[:, 0] if row.method == "esik" else methods[row.method].predict_proba(X)[:, 1]
            masks[row.method] = prob >= row.threshold
        for method, keep in masks.items():
            pred = decide(frame, keep)
            pred.to_csv(root / f"{split}_{method}.csv", index=False)
            if method == winner:
                pred.to_csv(root / f"{split}_selected.csv", index=False)
            if split == "validation":
                metrics = official(pred, questions, indices)
                misses = sum(bool(r["gold"]) and not k for r, k in zip(data, keep))
                table.append(dict(method=method, selected=method == winner,
                                  missed_answerable=misses, **metrics))
    pd.DataFrame(table).to_csv(root / "decision_validation.csv", index=False)
    print("Geliştirme kümesinde seçilen:", name, stage, winner)
