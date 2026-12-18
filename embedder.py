import time
import numpy as np
from google import genai
from google.genai import types

CLIENT = genai.Client(api_key=open("key.txt").read().strip())
MODEL = "gemini-embedding-001"   # multilingual: handles Hindi, Marathi, English

def embed(texts, query=False, batch_size=50):
    task = "RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT"
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        for attempt in range(5):
            try:
                res = CLIENT.models.embed_content(
                    model=MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task, output_dimensionality=768),
                )
                break
            except Exception as e:
                if attempt == 4:
                    raise RuntimeError(f"Embedding API failed: {e}") from e
                time.sleep(2 ** attempt)   # backs off on free-tier rate limits
        out.extend(e.values for e in res.embeddings)
    v = np.array(out, dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)