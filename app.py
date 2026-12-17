import json, numpy as np, streamlit as st
from embedder import embed

chunks = json.load(open("chunks.json", encoding="utf-8"))
vecs = np.load("vecs.npy")

st.title("Study Search")
q = st.text_input("Ask in any language")
if q:
    qv = embed([q], query=True)[0]
    qv = qv / np.linalg.norm(qv)
    scores = vecs @ qv
    for i in np.argsort(-scores)[:5]:
        c = chunks[i]
        st.markdown(f"**{c['file']}**, page {c['page']} (score {scores[i]:.2f})")
        st.write(c["text"])
        st.divider()