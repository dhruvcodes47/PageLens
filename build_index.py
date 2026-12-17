import json, numpy as np
from embedder import embed

chunks = json.load(open("chunks.json", encoding="utf-8"))
vecs = []
for i in range(0, len(chunks), 32):
    vecs.append(embed([c["text"] for c in chunks[i:i+32]]))
vecs = np.vstack(vecs)
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
np.save("vecs.npy", vecs)
print("saved", vecs.shape)