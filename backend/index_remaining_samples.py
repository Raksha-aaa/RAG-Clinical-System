import os
from app.database import SessionLocal, Document
from app.rag_pipeline import process_pdf

db = SessionLocal()

samples = [
    {
        "name": "Diabetes_Textbook.pdf",
        "file": os.path.join("sample_demo_files", "Diabetes_Textbook.pdf"),
        "scope": "knowledge_base",
        "doc_type": "textbook",
        "patient_id": None
    },
    {
        "name": "Blood_Report_PAT-2026-000101.pdf",
        "file": os.path.join("sample_demo_files", "Blood_Report.pdf"),
        "scope": "patient",
        "doc_type": "blood_report",
        "patient_id": "PAT-2026-000101"
    },
    {
        "name": "Chest_XRay_PAT-2026-000101.pdf",
        "file": os.path.join("sample_demo_files", "Chest_XRay_Report.pdf"),
        "scope": "patient",
        "doc_type": "radiology_report",
        "patient_id": "PAT-2026-000101"
    }
]

for s in samples:
    existing = db.query(Document).filter(Document.name == s["name"]).first()
    if not existing:
        doc = Document(
            name=s["name"],
            file_path=s["file"],
            status="completed",
            approval_status="ACTIVE",
            scope=s["scope"],
            patient_id=s["patient_id"],
            document_type=s["doc_type"],
            version="1.0"
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
        doc_id = doc.id
    else:
        doc_id = existing.id
        existing.status = "completed"
        existing.approval_status = "ACTIVE"
        db.commit()

    chunk_cnt = process_pdf(
        file_path=s["file"],
        filename=s["name"],
        doc_id=doc_id,
        scope=s["scope"],
        patient_id=s["patient_id"],
        version="1.0",
        document_type=s["doc_type"]
    )
    doc = db.query(Document).filter(Document.id == doc_id).first()
    doc.chunk_count = chunk_cnt
    db.commit()
    print(f"Indexed {s['name']} (DocID={doc_id}, Scope={s['scope']}): {chunk_cnt} chunks.")

print("All sample documents successfully indexed into active vector store and BM25!")
