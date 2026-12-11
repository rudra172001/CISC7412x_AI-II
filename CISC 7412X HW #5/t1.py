import os
import re
import time
import zipfile
from collections import Counter

# everything is read from / saved next to this file
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "dataset")
LIMIT_MB = 100
NUM_MERGES = 2000


def read_words(folder, limit_mb):
    counts = Counter()
    total = 0
    books = 0
    errors = 0

    for root, dirs, files in os.walk(folder, onerror=print):
        dirs.sort()
        for name in sorted(files):
            low = name.lower()
            # skip non zips and the html copies
            if not low.endswith(".zip") or low.endswith("_h.zip"):
                continue

            try:
                z = zipfile.ZipFile(os.path.join(root, name))
                for inner in z.namelist():
                    if inner.lower().endswith(".txt"):
                        raw = z.read(inner)
                        text = raw.decode("latin-1").lower()
                        counts.update(re.findall(r"\w+|[^\w\s]", text))
                        total += len(raw)
                        books += 1
                z.close()
            except Exception as e:
                errors += 1
                if errors <= 5:
                    print("skipped", name, "->", e)

            if total > limit_mb * 1024 * 1024:
                return counts, books, total

    return counts, books, total


def train(counts, num_merges):
    words = []
    freqs = []
    for w, c in counts.items():
        words.append(list(w) + ["</w>"])
        freqs.append(c)

    # count every pair once, and remember which words have it
    pairs = Counter()
    where = {}
    for i, w in enumerate(words):
        for a, b in zip(w, w[1:]):
            pairs[(a, b)] += freqs[i]
            where.setdefault((a, b), set()).add(i)

    merges = []
    for m in range(num_merges):
        best = max(pairs, key=pairs.get)
        if pairs[best] <= 0:
            break
        merges.append((best, pairs[best]))
        new = best[0] + best[1]

        # only fix the words that had this pair
        for i in where.pop(best):
            w = words[i]
            f = freqs[i]
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] -= f

            out = []
            j = 0
            while j < len(w):
                if j < len(w) - 1 and w[j] == best[0] and w[j + 1] == best[1]:
                    out.append(new)
                    j += 2
                else:
                    out.append(w[j])
                    j += 1
            words[i] = out

            for a, b in zip(out, out[1:]):
                pairs[(a, b)] += f
                where.setdefault((a, b), set()).add(i)

        if (m + 1) % 200 == 0:
            print("merge", m + 1, "done")

    return merges


def build_vocab(counts, merges):
    vocab = {}
    chars = sorted(set(c for w in counts for c in w))
    for t in chars + ["</w>"]:
        vocab[t] = len(vocab)
    for (a, b), f in merges:
        if a + b not in vocab:
            vocab[a + b] = len(vocab)
    return vocab


def encode(text, merges, vocab):
    rank = {}
    for i, (p, f) in enumerate(merges):
        rank[p] = i

    ids = []
    for word in re.findall(r"\w+|[^\w\s]", text.lower()):
        w = list(word) + ["</w>"]
        while len(w) > 1:
            # find the pair that was learned earliest
            best = None
            for k in range(len(w) - 1):
                r = rank.get((w[k], w[k + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, k)
            if best is None:
                break
            k = best[1]
            w = w[:k] + [w[k] + w[k + 1]] + w[k + 2:]
        for t in w:
            ids.append(vocab[t])
    return ids


def decode(ids, vocab):
    back = {}
    for t, i in vocab.items():
        back[i] = t
    text = ""
    for i in ids:
        text += back[i]
    return text.replace("</w>", " ").strip()


start = time.time()

counts, books, total = read_words(DATA, LIMIT_MB)
print("books read:", books)
print("text size:", round(total / 1024 / 1024, 1), "MB")
print("unique words:", len(counts))
if books == 0:
    print("no books found in", DATA)
    exit()

merges = train(counts, NUM_MERGES)
vocab = build_vocab(counts, merges)

with open(os.path.join(HERE, "merges.txt"), "w") as f:
    for i, ((a, b), freq) in enumerate(merges):
        f.write(f"{i + 1}\t{a} + {b} -> {a + b}\t{freq}\n")

with open(os.path.join(HERE, "vocab.txt"), "w") as f:
    for t, i in vocab.items():
        f.write(f"{i}\t{t}\n")

print("\nfirst 20 merges:")
for i, ((a, b), freq) in enumerate(merges[:20]):
    print(i + 1, a, "+", b, "->", a + b, " (", freq, ")")

print("\nvocab size:", len(vocab))
print("last 10 tokens:", list(vocab)[-10:])



print("\ntime:", round(time.time() - start), "sec")
