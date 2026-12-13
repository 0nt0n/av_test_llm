"""Ячейка для сессии 05_hybrid.ipynb: запускать через %run -i после обучения.

Скрипт читает переменные этой сессии (модель, val, decode) и сам по себе не стартует.
"""
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import solve as cpu

def candidate_scores(train_rows, rows):
    pattern = cpu.extractor(train_rows)
    feats, targets, _, _ = cpu.dataset(train_rows, pattern)
    vectorizer = DictVectorizer(dtype=np.float32)
    matrix = vectorizer.fit_transform(feats)
    del feats
    ranker = LogisticRegression(solver="liblinear", C=0.5).fit(matrix, targets)
    by_chat = []
    for row in rows:
        candidates = list(cpu.examples(row, pattern))
        scores = {}
        if candidates:
            matrix = vectorizer.transform([f for _, f in candidates])
            for (span, _), score in zip(candidates, ranker.decision_function(matrix)):
                scores[span] = max(scores.get(span, -np.inf), float(score))
        by_chat.append(scores)
    return by_chat

@torch.inference_mode()
def hybrid_options(checkpoint, cpu_scores):
    checkpoint.eval()
    options = [{} for _ in val]
    for tokens, items in DataLoader(validation, batch_size=BATCH, collate_fn=collate):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = checkpoint(**tokens)
        for starts, ends, item in zip(out.start_logits.float().cpu().numpy(),
                                      out.end_logits.float().cpu().numpy(), items):
            idx = item["idx"]
            text = val_text[idx]
            score, raw = decode(starts, ends, item, text)
            pool = options[idx]
            if raw != "NONE":
                pool[raw] = max(pool.get(raw, -np.inf), score)
            # Locate each candidate at exact token boundaries in a buyer message.
            offs, owners = item["offsets"], item["owner"]
            end_at = {b: j for j, (_, b) in enumerate(offs) if owners[j] >= 0}
            lengths = {len(s) for s in cpu_scores[idx]}
            for i in np.flatnonzero(owners >= 0):
                a = offs[i, 0]
                for length in lengths:
                    b = a + length
                    j = end_at.get(b)
                    if j is None or j < i or j-i >= 20 or owners[i] != owners[j]:
                        continue
                    span = text[a:b]
                    if span in cpu_scores[idx]:
                        value = float(starts[i]+ends[j] - (starts[0]+ends[0]))
                        pool[span] = max(pool.get(span, -np.inf), value)
    return options

def choices(options, cpu_scores, weight):
    result = []
    for pool, scores in zip(options, cpu_scores):
        ranked = [(qa + weight*np.clip(scores.get(span, 0), -5, 5), span)
                  for span, qa in pool.items()]
        result.append(max(ranked, key=lambda x:x[0], default=(-np.inf, "NONE")))
    return result

def compare():
    scores = candidate_scores(train, val)
    checkpoint = AutoModelForQuestionAnswering.from_pretrained(OUTPUT / "best").to(device)
    options = hybrid_options(checkpoint, scores)
    variants = {w: choices(options, scores, w) for w in (0., 0.5, 1., 2.)}
    # Fit the threshold and mixing weight only on the other folds.
    strata = [r["vertical"] + str(r["target"] != "NONE") for r in val]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    predictions = {name: ["NONE"]*len(val) for name in ("RuBERT","Hybrid")}
    for fit, hold in folds.split(val, strata):
        gold = [val[i] for i in fit]
        trials = []
        for weight, answers in variants.items():
            subset = [answers[i] for i in fit]
            for threshold in np.arange(-12, 12.1, 0.5):
                trials.append((evaluate(gold, subset, threshold)[0], weight, threshold))
        for name in predictions:
            allowed = trials if name == "Hybrid" else [x for x in trials if x[1]==0]
            _, w, threshold = max(allowed, key=lambda x:x[0])
            for i in hold:
                score, span = variants[w][i]
                predictions[name][i] = span if score >= threshold else "NONE"
    for name, answers in predictions.items():
        metric, details = evaluate(val, [(1., a) for a in answers], 0.)
        print(name, "OOF macro-F1", round(metric, 5), details)
    return predictions

hybrid_val_predictions = compare()
