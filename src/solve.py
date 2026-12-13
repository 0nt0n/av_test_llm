"""Run from the directory containing the dataset folder: python3 solve.py"""
import csv
import json
import math
import re
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def read(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def extractor(rows):
    patterns = set()
    for row in rows:
        s = row['target'].lower()
        if s != 'none':
            parts = re.split(r'(\d+)', s)
            patterns.add(''.join(r'\d+' if p.isdigit() else re.escape(p) for p in parts))
    # Prefer the longest matching price notation at each position.
    return re.compile(r'(?<!\w)(?:' + '|'.join(sorted(patterns, key=lambda x: (-len(x), x))) + r')(?!\w)', re.I)


def magnitude(s):
    m = re.search(r'\d+(?:[.,\s]\d+)*', s)
    if not m:
        return 0
    n = re.sub(r'\s','',m[0])
    parts = re.split('[.,]', n)
    if len(parts) > 2 or len(parts[-1]) == 3:
        n = ''.join(parts)
    scale = 1
    if re.search('мл|мил|лям', s.lower()):
        scale = 1e6
    elif re.search('[тк]', s.lower()):
        scale = 1e3
    return float(n.replace(',', '.')) * scale


def context(f, prefix, text, limit):
    words = re.findall(r'[а-яёa-z]+|\d+|[^\w\s]', text.lower())[:limit]
    for i, w in enumerate(words):
        w = 'NUM' if w.isdigit() else w[:6]
        f[prefix+w] = 1
        if i < 4:
            f[prefix+str(i)+w] = 1
            if i:
                f[prefix+prev+'_'+w] = 1
        prev = w


def examples(row, pattern):
    msgs = json.loads(row['payload'])
    candidates = []
    for i, m in enumerate(msgs):
        if m['side']:
            continue
        s = re.sub(r'<[^>]+>', lambda x: ' ' * len(x[0]), m['text'])
        for match in pattern.finditer(s):
            a,b = match.span()
            raw = m['text'][a:b]
            v = magnitude(raw)
            f = {'vertical='+row['vertical']:1, 'form='+re.sub(r'\d+', '#',raw.lower()):1,
                 'digits='+str(len(re.sub(r'\D','',raw))):1, 'value='+str(int(math.log10(max(1,v)))):1,
                 'alone':int(s.strip(' .!?\n') == raw), 'end':int(not s[b:].strip(' .!?\n')),
                 'question':int('?' in s), 'zeroend':int(raw.rstrip().endswith('0'))}
            left = re.findall(r'\w+|[^\w\s]', s[:a])
            context(f,'L',' '.join(reversed(left)),12)
            context(f,'R',s[b:],12)
            if i:
                context(f,'before',msgs[i-1]['text'],16)
            if i+1 < len(msgs):
                context(f,'after',msgs[i+1]['text'],16)
            candidates.append((raw,v,f))
    for j,(raw,v,f) in enumerate(candidates):
        f['largest'] = int(v == max(c[1] for c in candidates))
        f['last'] = int(j == len(candidates)-1)
        f['only'] = int(len(candidates)==1)
        yield raw,f


def dataset(rows, pattern):
    feats, labels, spans, ends = [], [], [], []
    for row in rows:
        for raw,f in examples(row,pattern):
            feats.append(f)
            labels.append(raw == row.get('target'))
            spans.append(raw)
        ends.append(len(spans))
    return feats,labels,spans,ends


def run(train, evaluation, thresholds):
    pattern = extractor(train)
    f,y,_,_ = dataset(train,pattern)
    vectorizer = DictVectorizer(dtype=np.float32)
    X = vectorizer.fit_transform(f)
    del f
    model = LogisticRegression(solver='liblinear', C=0.5).fit(X,y)
    f,_,spans,ends = dataset(evaluation,pattern)
    scores = model.predict_proba(vectorizer.transform(f))[:,1]
    result = []
    start = 0
    for row,end in zip(evaluation,ends):
        best = start + np.argmax(scores[start:end]) if end > start else None
        result.append(spans[best] if best is not None and scores[best]>=thresholds[row['vertical']] else 'NONE')
        start = end
    return result


if __name__ == '__main__':
    train,val,test = map(read,['train.csv','val.csv','test.csv'])
    thresholds = dict.fromkeys({r['vertical'] for r in train},0.40)
    pred = run(train,val,thresholds)
    metrics = []
    for vertical in sorted(thresholds):
        pairs = [(r['target'],p) for r,p in zip(val,pred) if r['vertical']==vertical]
        score = 2*sum(t==p!='NONE' for t,p in pairs)/sum((t!='NONE')+(p!='NONE') for t,p in pairs)
        metrics.append(score)
        print(vertical,round(score,4),flush=True)
    print('macro-F1',np.mean(metrics),flush=True)
    pred = run(train+val,test,thresholds)
    out = ROOT / "artifacts" / "cpu_logreg_answer.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open('w',encoding='utf-8',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['chat_id','target_price'])
        writer.writerows((r['chat_id'],p) for r,p in zip(test,pred))
    with out.open(encoding='utf-8',newline='') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ['chat_id','target_price']
        rows = list(reader)
    ids = [r['chat_id'] for r in rows]
    assert ids == [r['chat_id'] for r in test] and len(set(ids)) == len(ids)
    assert all(r['target_price'] for r in rows)
    print('Verified',len(ids),'rows')
