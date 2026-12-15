import csv
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from model import Encoder, encode, words
from prepare import KB, SEED


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    rows = list(csv.DictReader(open("local/sample.csv", encoding="utf8")))
    texts = np.array([r["text"] for r in rows])
    labels = sorted(r["id"] for r in KB)
    parent = {r["id"]: r["intent"] for r in KB}
    y = np.array([labels.index(r["label"]) for r in rows])
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
                       .split(texts, y, groups=[r["group"] for r in rows]))
    out = Path("models")
    out.mkdir(exist_ok=True)
    baseline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                             LogisticRegression(max_iter=500, class_weight="balanced"))
    baseline.fit(texts[train], y[train])
    joblib.dump(baseline, out / "baseline.pkl", compress=3)
    counts = Counter(w for t in texts[train] for w in words(t))
    vocab = {w: i+3 for i, w in enumerate(sorted(w for w in counts if counts[w] >= 2))}
    x = encode(texts, vocab)
    model = Encoder(len(vocab)+3, len(labels))
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    for epoch in range(18):
        for batch in torch.randperm(len(train)).split(64):
            idx = train[batch.numpy()]
            loss = torch.nn.functional.cross_entropy(model(x[idx]), torch.tensor(y[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(dict(weights=model.state_dict(), vocab=vocab, labels=labels), out / "encoder.pt")
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(chunk).argmax(1) for chunk in x[test].split(64)]).numpy()
    report = dict(train=len(train), test=len(test), distribution=dict(Counter(r["label"] for r in rows)))
    for name, result in [("baseline", baseline.predict(texts[test])), ("transformer", pred)]:
        broad = lambda ids: [parent[labels[i]] for i in ids]
        report[name] = dict(sub_f1=f1_score(y[test], result, average="macro"),
                            intent_f1=f1_score(broad(y[test]), broad(result), average="macro"),
                            errors=Counter(f"{labels[a]} -> {labels[b]}" for a,b in zip(y[test],result) if a!=b).most_common(5))
    Path("metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
