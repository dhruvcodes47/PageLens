import numpy as np, requests, time

URL = "https://api-3cf4b59f.bharatgen.com/v1/embeddings"
MODEL = "param2-embedding"
KEY = open("key.txt").read().strip()
QUERY_INSTRUCTION = "Retrieve text based on user query."

def embed(texts, query=False):
    body = {"model": MODEL, "input": texts}
    if query:
        body["instruction"] = QUERY_INSTRUCTION
    for attempt in range(3):
        r = requests.post(URL, json=body, timeout=60,
                          headers={"Authorization": f"Bearer {KEY}"})
        if r.status_code == 200:
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            return np.array([d["embedding"] for d in data])
        print("API error", r.status_code, r.text[:300])
        time.sleep(2)
    raise RuntimeError("Embedding API failed")