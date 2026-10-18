import json
from app.rag_pipeline import get_vector_store

idx, meta, arr = get_vector_store()
data = []
for i, c in enumerate(meta):
    data.append({
        "chunk_index": i,
        "chunk_id": c.get("id") or c.get("chunk_id"),
        "document_id": c.get("document_id"),
        "pdf_name": c.get("pdf_name"),
        "scope": c.get("scope"),
        "patient_id": c.get("patient_id"),
        "section": c.get("section"),
        "subsection": c.get("subsection"),
        "text": c.get("text")
    })

with open("all_corpus_chunks.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)

print(f"Dumped {len(data)} chunks to all_corpus_chunks.json")
