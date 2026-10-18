import json

with open("all_corpus_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

for i, c in enumerate(chunks):
    print(f"[{i:02d}] Doc {c['document_id']} | {c['pdf_name']} | Sec: {c['section']} | Sub: {c['subsection']}")
    print(f"     Preview: {c['text'][:120]}...\n")
