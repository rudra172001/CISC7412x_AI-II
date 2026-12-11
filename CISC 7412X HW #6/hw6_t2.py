import os
import re
import random
import zipfile
from collections import defaultdict, Counter

DATA = "dataset"
LIMIT_MB = 2000

# follow["the"]["king"] = how many times "king" came right after "the"
follow = defaultdict(Counter)
total = 0
books = 0

for root, dirs, files in os.walk(DATA):
    for name in files:
        low = name.lower()
        if not low.endswith(".zip") or low.endswith("_h.zip"):
            continue

        try:
            z = zipfile.ZipFile(os.path.join(root, name))
        except Exception:
            continue
        for inner in z.namelist():
            if inner.lower().endswith(".txt"):
                try:
                    raw = z.read(inner)
                except Exception:
                    continue
                text = raw.decode("utf-8", errors="ignore").lower()
                if "language: english" not in text[:5000]:
                    continue
                total += len(raw)
                books += 1

                # punctuation (or anything that isn't a letter) breaks the chain
                for chunk in re.split(r"[^a-z'\s]+", text):
                    words = chunk.split()
                    for a, b in zip(words, words[1:]):
                        follow[a][b] += 1
        z.close()

        if total > LIMIT_MB * 1024 * 1024:
            break
    if total > LIMIT_MB * 1024 * 1024:
        break

print("books read:", books)
print("text size:", round(total / 1024 / 1024, 1), "MB")
print("words with followers:", len(follow))


def probs(word):
    counts = follow[word]
    n = sum(counts.values())
    result = {}
    for w, c in counts.items():
        result[w] = c / n
    return result


# show part 1 for one word
print('\ntop 10 words after "the":')
p = probs("the")
for w in sorted(p, key=p.get, reverse=True)[:10]:
    print(" ", w, round(p[w], 4))


def generate(length):
    words = list(follow)
    word = random.choice(words)
    out = [word]
    for i in range(length - 1):
        if word not in follow:
            word = random.choice(words)
        else:
            p = probs(word)
            word = random.choices(list(p), weights=list(p.values()))[0]
        out.append(word)
    return " ".join(out)


print("\ngenerated text:")
for i in range(3):
    print(f"\n{i + 1}.", generate(60))