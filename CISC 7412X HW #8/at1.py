import os
import re
import json
import zipfile
import urllib.request

DATA = "dataset"
LIMIT = 850
OLLAMA = "http://localhost:11434"
MODEL = "llama3.2:3b"
CATEGORIES = ["fiction", "poetry", "drama", "history", "biography", "religion",
              "philosophy", "science", "travel", "children", "reference", "other"]


def call(url, payload=None):
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


print("using model:", MODEL)


def read_book(path):
    z = zipfile.ZipFile(path)
    text = ""
    for inner in z.namelist():
        if inner.lower().endswith(".txt"):
            text = z.read(inner).decode("utf-8", errors="ignore")
            break
    z.close()
    if not text:
        return None

    head = text[:3000]
    title = re.search(r"title:\s*(.+)", head, re.IGNORECASE)
    lang = re.search(r"language:\s*(.+)", head, re.IGNORECASE)
    title = title.group(1).strip() if title else "unknown"
    lang = lang.group(1).strip() if lang else "unknown"

    # skip the gutenberg license header if we can find where the book starts
    start = text.find("*** START OF")
    if start == -1:
        start = text.find("*END*")
    if start != -1:
        text = text[start:]
        text = text[text.find("\n") + 1:]

    return title, lang, text[:1500]


def classify(title, sample):
    prompt = ("Classify this book into exactly one of these categories: "
              + ", ".join(CATEGORIES) + ".\n\n"
              + "Title: " + title + "\n\nStart of the book:\n" + sample
              + "\n\nAnswer with only the category word.")
    answer = call(OLLAMA + "/api/generate", {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 10},   # one word answer, no long rambling
    })["response"].lower()

    for c in CATEGORIES:
        if c in answer:
            return c
    return "other"


def save(results):
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)


results = []
seen = set()
for root, dirs, files in os.walk(DATA):
    dirs.sort()
    for name in sorted(files):
        if len(results) >= LIMIT:
            break
        low = name.lower()
        if not low.endswith(".zip") or low.endswith("_h.zip"):
            continue

        path = os.path.join(root, name)
        try:
            book = read_book(path)
        except Exception:
            continue
        if book is None:
            continue

        title, lang, sample = book
        # same book is often stored 2-3 times (plain, -8, U versions), only do it once
        if title != "unknown":
            if title in seen:
                continue
            seen.add(title)

        category = classify(title, sample)
        results.append({"path": path, "title": title, "language": lang, "category": category})
        print(category, "|", title[:60], flush=True)

        # save as we go, so nothing is lost if it stops halfway
        if len(results) % 50 == 0:
            save(results)

    if len(results) >= LIMIT:
        break

save(results)

print("\ndone:", len(results), "books -> results.json")
counts = {}
for r in results:
    counts[r["category"]] = counts.get(r["category"], 0) + 1
for c in sorted(counts, key=counts.get, reverse=True):
    print(" ", c, counts[c])