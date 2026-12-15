import csv
import json
from pathlib import Path
from sklearn.metrics import f1_score
from triage import KB, triage

cases = list(csv.DictReader(open("cases.tsv", encoding="utf8"), delimiter="\t"))
outputs = [triage(r["text"]) for r in cases]
scores = {k: f1_score([r[k] for r in cases], [o[k] for o in outputs], average="macro")
          for k in ("sentiment", "urgency")}
gold, pred = set(), set()
known = [(r, o) for r, o in zip(cases, outputs) if r["id"] != "-"]
for i, (row, output) in enumerate(zip(cases, outputs)):
    for pair in filter(None, row["entities"].split("|")):
        kind, value = pair.split("=")
        start = row["text"].index(value)
        gold.add((i, kind, start, start + len(value)))
    pred.update((i, e["type"], e["start"], e["end"]) for e in output["entities"])
scores["entity_exact_f1"] = 2*len(gold & pred)/(len(gold)+len(pred))
for k in (1, 3):
    scores[f"recall@{k}"] = sum(r["id"] in [h["id"] for h in o["hits"][:k]] for r,o in known)/len(known)
accepted = [(r,o) for r,o in zip(cases, outputs) if o["source"]]
steps = {r["id"]:r["step"] for r in KB}
scores.update(accepted=len(accepted), relevant=sum(r["id"]==o["source"] for r,o in accepted),
              verbatim=sum(steps[o["source"]]==o["draft"] for _,o in accepted),
              refused_unknown=sum(r["id"]=="-" and o["source"] is None for r,o in zip(cases,outputs)))
Path("checks.json").write_text(json.dumps(scores,indent=2))
print(scores)
