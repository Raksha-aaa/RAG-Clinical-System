import os
from app.database import SessionLocal, Document, Patient, PatientVitals, LabResult, RadiologyReport, ClinicalReport
from app.rag_pipeline import get_vector_store, get_bm25_index

db = SessionLocal()
docs = db.query(Document).all()
print(f"=== Database Documents ({len(docs)}) ===")
for d in docs:
    print(f"ID: {d.id} | Name: {d.name} | Status: {d.status} | Approval: {d.approval_status} | Scope: {d.scope} | Patient: {d.patient_id} | Chunks: {d.chunk_count}")

patients = db.query(Patient).all()
print(f"\n=== Patients ({len(patients)}) ===")
for p in patients:
    print(f"Patient ID: {p.id} | Name: {p.name} | Age: {p.age} | Assigned Doctor: {p.assigned_doctor_id}")

idx, meta, arr = get_vector_store()
print(f"\n=== Vector Store ===")
print(f"FAISS ntotal: {idx.ntotal if idx else 0}")
print(f"Metadata chunks count: {len(meta)}")
bm25 = get_bm25_index()
print(f"BM25 index count N: {bm25.N}")

print(f"\n=== Sample Chunks in Vector Store ===")
for i, c in enumerate(meta):
    print(f"[{i}] ID: {c.get('id') or c.get('chunk_id')} | DocID: {c.get('document_id')} | File: {c.get('pdf_name')} | Scope: {c.get('scope')} | Sec: {c.get('section')} | Chars: {len(c.get('text', ''))}")
    print(f"     Preview: {c.get('text', '')[:100]}...")
