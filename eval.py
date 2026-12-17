import json, numpy as np
from collections import defaultdict
from embedder import embed
from tests import tests

chunks = json.load(open("chunks.json", encoding="utf-8"))
vecs = np.load("vecs.npy")

qvecs = []
for i in range(0, len(tests), 32):
    qvecs.append(embed([t[1] for t in tests[i:i+32]], query=True))
qvecs = np.vstack(qvecs)
qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True)

def ok(i, f, kws):
    c = chunks[i]
    return c["file"] == f and any(k in c["text"].lower() for k in kws)

stats = defaultdict(lambda: [0, 0, 0])  # n, hit@1, hit@5
for (lang, q, f, kws), qv in zip(tests, qvecs):
    top = np.argsort(-(vecs @ qv))[:5]
    h1 = ok(top[0], f, kws)
    h5 = any(ok(i, f, kws) for i in top)
    for key in (lang, "ALL"):
        stats[key][0] += 1
        stats[key][1] += h1
        stats[key][2] += h5
    if not h5:
        print("MISS:", lang, "|", q)

for k, (n, a, b) in stats.items():
    print(f"{k}: n={n}  recall@1={a/n:.2f}  recall@5={b/n:.2f}")