import math
import random
import re
from collections import Counter


def load(path):
    data = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            label, text = line.rstrip("\n").split("\t", 1)
            data.append((label, text))
    return data


def words(text):
    return set(re.findall(r"[a-z0-9£$]+", text.lower()))


def train(data):
    n = Counter(label for label, _ in data)
    counts = {"spam": Counter(), "ham": Counter()}
    for label, text in data:
        counts[label].update(words(text))

    prior = {c: n[c] / len(data) for c in n}

    # skip rare words
    total = counts["spam"] + counts["ham"]
    vocab = [w for w in total if total[w] >= 5]

    # laplace smoothing
    prob = {}
    for c in ["spam", "ham"]:
        prob[c] = {w: (counts[c][w] + 1) / (n[c] + 2) for w in vocab}
    return prior, prob, vocab


def classify(text, prior, prob, vocab):
    msg_words = words(text)
    score = {}
    for c in ["spam", "ham"]:
        s = math.log(prior[c])
        for w in vocab:
            if w in msg_words:
                s += math.log(prob[c][w])
            else:
                s += math.log(1 - prob[c][w])
        score[c] = s

    # logs -> probability
    top = max(score.values())
    spam = math.exp(score["spam"] - top)
    ham = math.exp(score["ham"] - top)
    p = spam / (spam + ham)
    return ("spam" if p > 0.5 else "ham"), p


data = load("sms+spam+collection/SMSSpamCollection")
random.seed(1)
random.shuffle(data)
cut = int(len(data) * 0.8)
train_data, test_data = data[:cut], data[cut:]

prior, prob, vocab = train(train_data)
print("P(spam) =", round(prior["spam"], 3))
print("P(ham) =", round(prior["ham"], 3))

correct = 0
for label, text in test_data:
    if classify(text, prior, prob, vocab)[0] == label:
        correct += 1
accuracy = correct / len(test_data) * 100
print("Accuracy:", round(accuracy, 2), "%")
print()

tests = [
    "You have won a free ticket to the Bahamas! Text CLAIM to 81010",
    "hey are you coming to class tomorrow",
    "Call now to get your cash prize, only 150p per msg",
    "ok see you at 6",
    "Your free ringtone is waiting, reply YES to get it",
    "can you send me the notes from today",
]
for t in tests:
    label, p = classify(t, prior, prob, vocab)
    print(t)
    print("Prediction:", label)
    print("P(spam):", round(p, 4))
    print("P(ham):", round(1 - p, 4))
    print()