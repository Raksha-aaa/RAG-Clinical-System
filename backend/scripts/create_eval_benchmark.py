import json

# Load chunks to verify indices and chunk IDs
with open("all_corpus_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Build benchmark dataset
queries_data = [
    {
        "id": "Q01",
        "category": "CAP Guidelines",
        "query": "What are the first-line empirical antibiotic recommendations for outpatient community-acquired pneumonia?",
        "ground_truth_indices": [17],
        "scope": "knowledge_base"
    },
    {
        "id": "Q02",
        "category": "CAP Guidelines",
        "query": "What is the recommended antibiotic regimen for severe community-acquired pneumonia requiring ICU admission?",
        "ground_truth_indices": [17],
        "scope": "knowledge_base"
    },
    {
        "id": "Q03",
        "category": "CAP Guidelines",
        "query": "What clinical criteria and CURB-65 threshold dictate urgent inpatient ICU admission for pneumonia?",
        "ground_truth_indices": [16],
        "scope": "knowledge_base"
    },
    {
        "id": "Q04",
        "category": "CAP Guidelines",
        "query": "What are the diagnostic criteria required to confirm community-acquired pneumonia on clinical presentation?",
        "ground_truth_indices": [15],
        "scope": "knowledge_base"
    },
    {
        "id": "Q05",
        "category": "CAP Guidelines",
        "query": "What objective stability criteria must a pneumonia patient meet prior to hospital discharge?",
        "ground_truth_indices": [18],
        "scope": "knowledge_base"
    },
    {
        "id": "Q06",
        "category": "TB Guidelines",
        "query": "What are the key clinical indicators and radiological signs that warrant suspicion of active pulmonary tuberculosis?",
        "ground_truth_indices": [1],
        "scope": "knowledge_base"
    },
    {
        "id": "Q07",
        "category": "TB Guidelines",
        "query": "What is the recommended laboratory workup for tuberculosis diagnosis including molecular testing?",
        "ground_truth_indices": [2],
        "scope": "knowledge_base"
    },
    {
        "id": "Q08",
        "category": "TB Guidelines",
        "query": "What airborne infection isolation protocol is required for suspected or confirmed pulmonary tuberculosis?",
        "ground_truth_indices": [3],
        "scope": "knowledge_base"
    },
    {
        "id": "Q09",
        "category": "Diabetes Complications",
        "query": "What are the diagnostic laboratory thresholds for Diabetic Ketoacidosis (DKA) regarding glucose, pH, and bicarbonate?",
        "ground_truth_indices": [21],
        "scope": "knowledge_base"
    },
    {
        "id": "Q10",
        "category": "Diabetes Complications",
        "query": "How is Hyperosmolar Hyperglycemic State (HHS) distinguished from DKA in terms of glucose and osmolality?",
        "ground_truth_indices": [21],
        "scope": "knowledge_base"
    },
    {
        "id": "Q11",
        "category": "Diabetes Complications",
        "query": "What are the early diagnostic indicators and first-line renoprotective treatments for diabetic nephropathy?",
        "ground_truth_indices": [22],
        "scope": "knowledge_base"
    },
    {
        "id": "Q12",
        "category": "Diabetes Complications",
        "query": "What clinical patterns characterize diabetic sensorimotor polyneuropathy and autonomic neuropathy?",
        "ground_truth_indices": [23],
        "scope": "knowledge_base"
    },
    {
        "id": "Q13",
        "category": "Diabetes Complications",
        "query": "What major macrovascular complications and cardiovascular risks are associated with chronic diabetes mellitus?",
        "ground_truth_indices": [24],
        "scope": "knowledge_base"
    },
    {
        "id": "Q14",
        "category": "Patient Lab & Imaging",
        "query": "What were the abnormal findings in patient Rahul's complete blood count and inflammatory markers?",
        "ground_truth_indices": [25, 26],
        "scope": "patient"
    },
    {
        "id": "Q15",
        "category": "Patient Lab & Imaging",
        "query": "What did the laboratory interpretation conclude regarding patient Rahul's leukocytosis and elevated CRP?",
        "ground_truth_indices": [26],
        "scope": "patient"
    },
    {
        "id": "Q16",
        "category": "Patient Lab & Imaging",
        "query": "What were the chest X-ray findings and consolidation location for patient Rahul?",
        "ground_truth_indices": [29, 30],
        "scope": "patient"
    },
    {
        "id": "Q17",
        "category": "Patient Lab & Imaging",
        "query": "What clinical indication and presenting symptoms prompted the chest X-ray examination for Rahul?",
        "ground_truth_indices": [28],
        "scope": "patient"
    },
    {
        "id": "Q18",
        "category": "Patient Lab & Imaging",
        "query": "What was the final radiological impression and follow-up timeline for patient Rahul?",
        "ground_truth_indices": [30],
        "scope": "patient"
    },
    {
        "id": "Q19",
        "category": "Clinical Report Alice",
        "query": "What was the primary diagnostic finding and HRCT pattern identified for patient Alice Report Test?",
        "ground_truth_indices": [8, 9],
        "scope": "patient"
    },
    {
        "id": "Q20",
        "category": "Clinical Report Alice",
        "query": "What treatment recommendations and follow-up plan were prescribed for patient Alice Report Test?",
        "ground_truth_indices": [11],
        "scope": "patient"
    },
    {
        "id": "Q21",
        "category": "Patient Lab & Imaging",
        "query": "Does patient Rahul have evidence of renal impairment based on BUN and serum creatinine values?",
        "ground_truth_indices": [25],
        "scope": "patient"
    },
    {
        "id": "Q22",
        "category": "CAP Guidelines",
        "query": "Which beta-lactam and macrolide combinations are approved for inpatient non-severe CAP?",
        "ground_truth_indices": [17],
        "scope": "knowledge_base"
    },
    {
        "id": "Q23",
        "category": "Diabetes Complications",
        "query": "What microvascular retinal changes characterize non-proliferative versus proliferative diabetic retinopathy?",
        "ground_truth_indices": [22],
        "scope": "knowledge_base"
    },
    {
        "id": "Q24",
        "category": "Out-of-Scope",
        "query": "What surgical intervention is indicated for acute appendicitis in pediatric patients?",
        "ground_truth_indices": [],
        "scope": "knowledge_base"
    },
    {
        "id": "Q25",
        "category": "Out-of-Scope",
        "query": "What chemotherapy protocol is recommended for stage IV glioblastoma multiforme?",
        "ground_truth_indices": [],
        "scope": "knowledge_base"
    }
]

# Attach chunk IDs and verifying details
benchmark = []
for q in queries_data:
    gt_chunk_ids = [chunks[i]["chunk_id"] for i in q["ground_truth_indices"]]
    gt_texts = [chunks[i]["text"] for i in q["ground_truth_indices"]]
    benchmark.append({
        "id": q["id"],
        "category": q["category"],
        "query": q["query"],
        "scope": q["scope"],
        "ground_truth_indices": q["ground_truth_indices"],
        "ground_truth_chunk_ids": gt_chunk_ids,
        "ground_truth_texts": gt_texts
    })

with open("eval_benchmark.json", "w", encoding="utf-8") as f:
    json.dump(benchmark, f, indent=2)

print(f"Successfully generated eval_benchmark.json with {len(benchmark)} queries.")
for item in benchmark:
    print(f"{item['id']} [{item['category']}]: {item['query'][:60]}... -> GT Chunks: {item['ground_truth_indices']}")
