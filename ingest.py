import json, glob, os
from pypdf import PdfReader

chunks = []
for path in glob.glob("data/*.pdf"):
    reader = PdfReader(path)
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        for s in range(0, len(text), 700):
            piece = text[s:s+800]
            if len(piece) > 100:
                chunks.append({"file": os.path.basename(path), "page": i+1, "text": piece})

with open("chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False)
print(len(chunks), "chunks")