import csv
import hashlib
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

KB = list(csv.DictReader(open("kb.tsv", encoding="utf8"), delimiter="\t"))
SEED = 42


def prepare():
    rng = random.Random(SEED)
    rules = [(row["id"], re.compile(row["pattern"], re.I)) for row in KB]
    pools = defaultdict(list)
    counts = Counter()
    seen = set()
    for path in sorted(Path(".").glob("telecom*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["speaker"] != "client":
                    continue
                text = row["text"].strip()
                if re.search(r"\bpin\b|@|\d{5}", text, re.I):
                    continue
                key = hashlib.sha256(" ".join(text.lower().split()).encode()).digest()[:16]
                if key in seen:
                    continue
                seen.add(key)
                matches = [label for label, rule in rules if rule.search(text)]
                if len(matches) != 1:
                    continue
                label = matches[0]
                counts[label] += 1
                item = (row["conversation_id"], text, label)
                pool = pools[label]
                if len(pool) < 400:
                    pool.append(item)
                else:
                    index = rng.randrange(counts[label])
                    if index < 400:
                        pool[index] = item
    if len(pools) != len(KB):
        raise ValueError("Check input CSV files and topic coverage")
    Path("local").mkdir(exist_ok=True)
    with open("local/sample.csv", "w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(["group", "text", "label"])
        for label in sorted(pools):
            writer.writerows(pools[label])
    print(counts)


if __name__ == "__main__":
    prepare()
