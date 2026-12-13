"""CPU ranker on the new price spans: logistic regression vs CatBoost.

Pattern and thresholds are fit without val. Val is scored once.
"""
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier, Pool

from price_rules import extra_spans

DATA = Path(__file__).resolve().parents[1] / "data"
SEED = 42
EXTRA = re.compile(
    r"(?P<num>\d+(?:(?:[ \u00a0]\d{3}(?!\d))|(?:[.,]\d+))*)"
    r"(?:[ \u00a0]*(?:тысяч[аи]?|тыс\.?|млн\.?|миллион(?:а|ов)?|лям(?:а|ов)?|тр|[кт]))?"
    r"(?:[ \u00a0]*(?:рублей|рубля|рубль|руб\.?|р\.?|₽))?",
    re.I,
)
TOKEN = re.compile(r"[а-яёa-z]+|\d+|[^\w\s]", re.I)
COMPACT_CATS = (
    ["vertical", "form"]
    + [f"L{i}" for i in range(1, 7)]
    + [f"R{i}" for i in range(1, 5)]
    + [f"P{i}" for i in range(1, 5)]
    + [f"N{i}" for i in range(1, 4)]
)
COMPACT_NUMS = [
    "n", "pos", "from_end", "digits", "log_value", "span_len",
    "alone", "end", "question", "zeroend", "largest", "last", "only",
    "has_letter", "has_mark",
]


def read_split(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def extractor(rows):
    patterns = set()
    for row in rows:
        text = row["target"].lower()
        if text != "none":
            parts = re.split(r"(\d+)", text)
            patterns.add("".join(r"\d+" if part.isdigit() else re.escape(part) for part in parts))
    body = "|".join(sorted(patterns, key=lambda item: (-len(item), item)))
    return re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.I)


def magnitude(text):
    match = re.search(r"\d+(?:[.,\s]\d+)*", text)
    if not match:
        return 0.0
    number = re.sub(r"\s", "", match[0])
    parts = re.split(r"[.,]", number)
    if len(parts) > 2 or len(parts[-1]) == 3:
        number = "".join(parts)
    lowered = text.lower()
    scale = 1e6 if re.search(r"мл|мил|лям", lowered) else 1e3 if re.search(r"[тк]", lowered) else 1
    return float(number.replace(",", ".")) * scale


def tokens(text, limit):
    words = []
    for token in TOKEN.findall(text.lower()):
        words.append("NUM" if token.isdigit() else token[:20])
        if len(words) == limit:
            break
    return words


def context(features, prefix, text, limit):
    words = re.findall(r"[а-яёa-z]+|\d+|[^\w\s]", text.lower())[:limit]
    previous = ""
    for index, word in enumerate(words):
        word = "NUM" if word.isdigit() else word[:6]
        features[prefix + word] = 1
        if index < 4:
            features[prefix + str(index) + word] = 1
            if index:
                features[prefix + previous + "_" + word] = 1
        previous = word


def pad(words, size):
    return words[:size] + [""] * (size - len(words[:size]))


def candidates(row, pattern):
    messages = json.loads(row["payload"])
    found = []
    for index, message in enumerate(messages):
        if message["side"]:
            continue
        masked = re.sub(r"<[^>]+>", lambda item: " " * len(item[0]), message["text"])
        spans = {(hit.start(), hit.end()) for hit in pattern.finditer(masked)}
        for hit in EXTRA.finditer(masked):
            spans.add(hit.span())
            spans.add(hit.span("num"))
        spans.update(extra_spans(message["text"]))
        for start, end in sorted(spans):
            if not (0 <= start < end <= len(message["text"])):
                continue
            raw = message["text"][start:end]
            if not raw.strip():
                continue
            value = magnitude(raw)
            wide = {
                "vertical=" + row["vertical"]: 1,
                "form=" + re.sub(r"\d+", "#", raw.lower()): 1,
                "digits=" + str(len(re.sub(r"\D", "", raw))): 1,
                "value=" + str(int(math.log10(max(1.0, value)))): 1,
                "alone": int(masked.strip(" .!?\n") == raw),
                "end": int(not masked[end:].strip(" .!?\n")),
                "question": int("?" in masked),
                "zeroend": int(raw.rstrip().endswith("0")),
            }
            left_words = re.findall(r"[а-яёa-z]+|\d+|[^\w\s]", masked[:start].lower())
            context(wide, "L", " ".join(reversed(left_words)), 12)
            left = list(reversed([
                "NUM" if token.isdigit() else token[:20]
                for token in TOKEN.findall(masked[:start].lower())
            ][-12:]))
            context(wide, "R", masked[end:], 12)
            if index:
                context(wide, "before", messages[index - 1]["text"], 16)
            if index + 1 < len(messages):
                context(wide, "after", messages[index + 1]["text"], 16)
            compact = {
                "digits": len(re.sub(r"\D", "", raw)),
                "log_value": math.log10(max(1.0, value)),
                "span_len": len(raw),
                "alone": wide["alone"],
                "end": wide["end"],
                "question": wide["question"],
                "zeroend": wide["zeroend"],
                "has_letter": int(any(ch.isalpha() for ch in raw)),
                "has_mark": int(any(ch in raw for ch in "₽$€")),
                "vertical": row["vertical"],
                "form": re.sub(r"\d+", "#", raw.lower()),
            }
            for key, word in zip((f"L{i}" for i in range(1, 7)), pad(left, 6)):
                compact[key] = word
            right = tokens(masked[end:], 4)
            for key, word in zip((f"R{i}" for i in range(1, 5)), pad(right, 4)):
                compact[key] = word
            previous = tokens(messages[index - 1]["text"], 4) if index else []
            following = tokens(messages[index + 1]["text"], 3) if index + 1 < len(messages) else []
            for key, word in zip((f"P{i}" for i in range(1, 5)), pad(previous, 4)):
                compact[key] = word
            for key, word in zip((f"N{i}" for i in range(1, 4)), pad(following, 3)):
                compact[key] = word
            found.append((raw, value, wide, compact))
    if not found:
        return []
    highest = max(item[1] for item in found)
    last = len(found) - 1
    only = int(len(found) == 1)
    rows = []
    for pos, (raw, value, wide, compact) in enumerate(found):
        wide["largest"] = int(value == highest)
        wide["last"] = int(pos == last)
        wide["only"] = only
        compact.update({
            "n": len(found),
            "pos": pos,
            "from_end": last - pos,
            "largest": wide["largest"],
            "last": wide["last"],
            "only": only,
        })
        rows.append((raw, wide, compact))
    return rows


def tables(rows, pattern):
    wides, compacts, labels, spans, ends = [], [], [], [], []
    for row in rows:
        items = candidates(row, pattern)
        for raw, wide, compact in items:
            wides.append(wide)
            compacts.append(compact)
            labels.append(int(raw == row["target"]))
            spans.append(raw)
        ends.append(len(spans))
    return wides, compacts, np.asarray(labels, dtype=np.int32), spans, ends


def pools_from_scores(scores, spans, ends):
    chats = []
    start = 0
    for end in ends:
        pool = {}
        for score, span in zip(scores[start:end], spans[start:end]):
            pool[span] = max(pool.get(span, -1e9), float(score))
        chats.append(pool)
        start = end
    return chats


def f1_of(golds, preds):
    correct = predicted = truth = 0
    for gold, pred in zip(golds, preds):
        correct += pred == gold != "NONE"
        predicted += pred != "NONE"
        truth += gold != "NONE"
    return 2 * correct / (predicted + truth) if predicted + truth else 0.0


def macro(rows, preds):
    scores = {}
    for vertical in sorted({row["vertical"] for row in rows}):
        chosen = [(row, pred) for row, pred in zip(rows, preds) if row["vertical"] == vertical]
        scores[vertical] = f1_of([row["target"] for row, _ in chosen], [pred for _, pred in chosen])
    return float(np.mean(list(scores.values()))), scores


def apply(chats, rows, thresholds):
    preds = []
    for pool, row in zip(chats, rows):
        if not pool:
            preds.append("NONE")
            continue
        span, score = max(pool.items(), key=lambda item: item[1])
        preds.append(span if score >= thresholds[row["vertical"]] else "NONE")
    return preds


def tune(chats, rows):
    observed = [score for pool in chats for score in pool.values()]
    low, high = np.quantile(observed, [0.02, 0.98]) if observed else (-1, 1)
    grid = np.linspace(low - 0.5, high + 0.5, 49)
    thresholds = {}
    details = {}
    for vertical in sorted({row["vertical"] for row in rows}):
        subset = [(chat, row) for chat, row in zip(chats, rows) if row["vertical"] == vertical]
        best_score, best_threshold = -1.0, float(grid[0])
        golds = [row["target"] for _, row in subset]
        for threshold in grid:
            preds = []
            for pool, _ in subset:
                if not pool:
                    preds.append("NONE")
                    continue
                span, score = max(pool.items(), key=lambda item: item[1])
                preds.append(span if score >= threshold else "NONE")
            score = f1_of(golds, preds)
            if score > best_score:
                best_score, best_threshold = score, float(threshold)
        thresholds[vertical] = best_threshold
        details[vertical] = round(best_score, 4)
    return thresholds, details


def report(name, chats, rows, thresholds):
    preds = apply(chats, rows, thresholds)
    score, by_vertical = macro(rows, preds)
    printable = {key: round(value, 4) for key, value in by_vertical.items()}
    print(name, "macro-F1", round(score, 4), printable, "thr", {k: round(v, 3) for k, v in thresholds.items()}, flush=True)
    return score


def coverage(rows, pattern):
    hit = total = 0
    for row in rows:
        if row["target"] == "NONE":
            continue
        total += 1
        spans = {raw for raw, _, _ in candidates(row, pattern)}
        hit += row["target"] in spans
    print(f"coverage {hit}/{total} = {hit / total:.4f}", flush=True)


def compact_frame(items):
    cats = COMPACT_CATS
    nums = COMPACT_NUMS
    columns = nums + cats
    frame = [[item[name] for name in columns] for item in items]
    cat_idx = list(range(len(nums), len(columns)))
    return frame, cat_idx


def main():
    train, val = read_split("train.csv"), read_split("val.csv")
    fit_rows, cal_rows = train_test_split(
        train, test_size=0.2, random_state=SEED,
        stratify=[row["vertical"] + str(row["target"] != "NONE") for row in train],
    )
    pattern = extractor(fit_rows)
    print("fit", len(fit_rows), "cal", len(cal_rows), "val", len(val), flush=True)
    coverage(val, pattern)

    print("building tables", flush=True)
    fit_w, fit_c, fit_y, _, _ = tables(fit_rows, pattern)
    cal_w, cal_c, _, cal_spans, cal_ends = tables(cal_rows, pattern)
    val_w, val_c, _, val_spans, val_ends = tables(val, pattern)
    print("candidates fit/cal/val", len(fit_w), len(cal_w), len(val_w), "positives", int(fit_y.sum()), flush=True)

    vectorizer = DictVectorizer(dtype=np.float32)
    fit_x = vectorizer.fit_transform(fit_w)
    cal_x = vectorizer.transform(cal_w)
    val_x = vectorizer.transform(val_w)
    print("wide features", fit_x.shape[1], flush=True)

    logreg = LogisticRegression(C=0.5, solver="liblinear", max_iter=200)
    logreg.fit(fit_x, fit_y)
    log_thresholds, log_cal = tune(pools_from_scores(logreg.decision_function(cal_x), cal_spans, cal_ends), cal_rows)
    print("logreg cal", log_cal, flush=True)
    report("logreg val", pools_from_scores(logreg.decision_function(val_x), val_spans, val_ends), val, log_thresholds)

    wide = CatBoostClassifier(
        iterations=250, depth=4, learning_rate=0.12, l2_leaf_reg=8,
        random_seed=SEED, verbose=50, allow_writing_files=False, thread_count=8,
        rsm=0.25,
    )
    wide.fit(fit_x, fit_y)
    wide_cal = wide.predict(cal_x, prediction_type="RawFormulaVal")
    wide_val = wide.predict(val_x, prediction_type="RawFormulaVal")
    wide_thresholds, wide_detail = tune(pools_from_scores(wide_cal, cal_spans, cal_ends), cal_rows)
    print("catboost-wide cal", wide_detail, flush=True)
    report("catboost-wide val", pools_from_scores(wide_val, val_spans, val_ends), val, wide_thresholds)

    fit_frame, cat_idx = compact_frame(fit_c)
    cal_frame, _ = compact_frame(cal_c)
    val_frame, _ = compact_frame(val_c)
    configs = {
        "catboost-compact": dict(iterations=500, depth=6, learning_rate=0.08, l2_leaf_reg=5),
        "catboost-deep": dict(iterations=700, depth=8, learning_rate=0.05, l2_leaf_reg=6),
    }
    for name, params in configs.items():
        compact = CatBoostClassifier(
            random_seed=SEED, verbose=100, allow_writing_files=False, thread_count=8, **params,
        )
        compact.fit(Pool(fit_frame, fit_y, cat_features=cat_idx))
        compact_cal = compact.predict(Pool(cal_frame, cat_features=cat_idx), prediction_type="RawFormulaVal")
        compact_val = compact.predict(Pool(val_frame, cat_features=cat_idx), prediction_type="RawFormulaVal")
        compact_thresholds, compact_detail = tune(pools_from_scores(compact_cal, cal_spans, cal_ends), cal_rows)
        print(name, "cal", compact_detail, flush=True)
        report(name + " val", pools_from_scores(compact_val, val_spans, val_ends), val, compact_thresholds)
        if name == "catboost-deep":
            ranked = compact.get_feature_importance(Pool(fit_frame, fit_y, cat_features=cat_idx))
            order = np.argsort(ranked)[::-1][:12]
            names = COMPACT_NUMS + COMPACT_CATS
            print("importance", [(names[index], round(float(ranked[index]), 2)) for index in order], flush=True)


if __name__ == "__main__":
    main()
