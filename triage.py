import argparse
import json
import re
from functools import lru_cache

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

from prepare import KB

ROUTES = dict(network="Network operations", billing="Billing desk", account="Account support",
              plans="Plan management", roaming="International services", technical="Device support")
PATTERNS = {
    "device": r"\b(?:iPhone(?: \d+(?: Pro(?: Max)?)?)?|Pixel(?: \d+)?|Galaxy S\d+)\b",
    "period": r"\b(?:since (?:yesterday|Monday|last night)|(?:for )?(?:\d+|two|three) (?:days|weeks|hours)|today|yesterday)\b",
    "service": r"\b(?:mobile data|voicemail|roaming|Wi-Fi|eSIM|SIM card)\b",
}


def details(text):
    entities = sorted((dict(type=k, text=m[0], start=m.start(), end=m.end())
                       for k, p in PATTERNS.items() for m in re.finditer(p, text, re.I)),
                      key=lambda x: x["start"])
    def has(pattern):
        return re.search(pattern, text, re.I)
    sentiment = "negative" if has(r"frustrat|annoy|angry|terrible|upset") else (
        "positive" if has(r"thank|great|happy|excellent") else "neutral")
    urgency = "high" if has(r"urgent|emergency|no service|locked out|cannot call|can't call") else (
        "medium" if has(r"slow|fail|drop|weak|unexpected|not working") else "low")
    return dict(entities=entities, sentiment=sentiment, urgency=urgency)


@lru_cache(maxsize=1)
def resources():
    model = joblib.load("models/baseline.pkl")
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vec.fit_transform([r["title"]+" "+r["step"] for r in KB])
    return model, vec, matrix


def triage(text):
    if not text.strip():
        raise ValueError("Enter a customer message")
    model, vec, matrix = resources()
    scores = (matrix @ vec.transform([text]).T).toarray().ravel()
    top = scores.argsort()[::-1][:3]
    article = KB[top[0]]
    probabilities = model.predict_proba([text])[0]
    label = sorted(r["id"] for r in KB)[model.classes_[probabilities.argmax()]]
    intent = next(r["intent"] for r in KB if r["id"] == label)
    supported = bool(scores[top[0]] >= .14 and probabilities.max() >= .25 and article["id"] == label)
    return dict(intent=intent, sub_intent=label, route=ROUTES[intent] if supported else "Agent review",
                **details(text), hits=[dict(id=KB[i]["id"], score=round(float(scores[i]), 3)) for i in top],
                source=label if supported else None,
                draft=article["step"] if supported else "Could you describe the issue in more detail so I can check the right support guidance?")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("message", nargs="?")
    message = parser.parse_args().message
    if message:
        print(json.dumps(triage(message), indent=2))
    else:
        while message := input("Client (Enter to exit)> ").strip():
            print(json.dumps(triage(message), indent=2))

