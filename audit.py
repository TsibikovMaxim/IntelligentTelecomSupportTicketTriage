"""Evaluate KB topic selection on a fixed sample of held-out corpus turns."""
import csv
import json
from pathlib import Path
from triage import triage

rows = list(csv.DictReader(open("local/sample.csv", encoding="utf8")))
cases = list(csv.DictReader(open("audit.tsv", encoding="utf8"), delimiter="\t"))
results = []
for case in cases:
    output = triage(rows[int(case["index"])]["text"])
    results.append(dict(index=int(case["index"]), expected=case["article"],
                        source=output["source"], top=[h["id"] for h in output["hits"]]))
known = [r for r in results if r["expected"] != "-"]
issued = [r for r in results if r["source"]]
report = dict(total=len(results), applicable=len(known), issued=len(issued),
              relevant=sum(r["source"]==r["expected"] for r in issued),
              recall_at_3=sum(r["expected"] in r["top"] for r in known)/len(known),
              results=results)
Path("audit.json").write_text(json.dumps(report,indent=2))
print({k:v for k,v in report.items() if k != "results"})
