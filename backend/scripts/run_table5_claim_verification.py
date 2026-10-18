import os
import sys
import json
import re
import numpy as np

# Ensure backend root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.rag_pipeline import get_embedding_model
from app.retrievers import get_cross_encoder_model
from app.nli_validator import check_clinical_contradiction

# Dataset of 40 representative medical claim-premise pairs directly grounded in actual corpus documents:
# 20 Supported (Positive), 10 Neutral/Unsupported (Negative), 10 Contradictory (Negative)
EVAL_CLAIMS_DATA = [
    # ----------------- DOC 1: PNEUMONIA GUIDELINE -----------------
    {
        "id": "C01",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "Diagnosis requires the presence of acute respiratory symptoms (cough, fever, dyspnea, pleuritic chest pain) accompanied by a new focal infiltrate on chest radiography and supported by systemic inflammatory markers (WBC > 11,000/uL or elevated CRP).",
        "hypothesis": "Community-acquired pneumonia diagnosis requires acute respiratory symptoms including cough and fever with a new focal radiographic infiltrate.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C02",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "Diagnosis requires the presence of acute respiratory symptoms (cough, fever, dyspnea, pleuritic chest pain) accompanied by a new focal infiltrate on chest radiography and supported by systemic inflammatory markers (WBC > 11,000/uL or elevated CRP).",
        "hypothesis": "Systemic inflammatory markers supporting pneumonia diagnosis include elevated CRP or leukocytosis exceeding 11,000/uL.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C03",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "Diagnosis requires the presence of acute respiratory symptoms (cough, fever, dyspnea, pleuritic chest pain) accompanied by a new focal infiltrate on chest radiography and supported by systemic inflammatory markers (WBC > 11,000/uL or elevated CRP).",
        "hypothesis": "Pneumonia diagnosis is confirmed when systemic inflammatory markers are decreased and leukocytosis is absent.",
        "ground_truth_label": "Contradiction"
    },
    {
        "id": "C04",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "Diagnosis requires the presence of acute respiratory symptoms (cough, fever, dyspnea, pleuritic chest pain) accompanied by a new focal infiltrate on chest radiography and supported by systemic inflammatory markers (WBC > 11,000/uL or elevated CRP).",
        "hypothesis": "Routine serial blood cultures should be drawn every four hours for all patients presenting with mild cough.",
        "ground_truth_label": "Neutral"
    },
    {
        "id": "C05",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "- Outpatient / Low Risk: Amoxicillin 1g TID orally or Doxycycline 100mg BID. - Inpatient Non-Severe CAP: Intravenous Beta-lactam (Ceftriaxone 1g-2g daily or Ampicillin-Sulbactam 1.5g Q6H) PLUS Macrolide (Azithromycin 500mg daily) or respiratory fluoroquinolone (Levofloxacin 750mg daily). - Severe / ICU Admission: Ceftriaxone 2g daily PLUS Azithromycin 500mg IV daily, with MRSA coverage (Vancomycin) if risk factors are present.",
        "hypothesis": "Oral Amoxicillin 1g TID or Doxycycline 100mg BID is recommended for outpatient low-risk CAP.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C06",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "- Outpatient / Low Risk: Amoxicillin 1g TID orally or Doxycycline 100mg BID. - Inpatient Non-Severe CAP: Intravenous Beta-lactam (Ceftriaxone 1g-2g daily or Ampicillin-Sulbactam 1.5g Q6H) PLUS Macrolide (Azithromycin 500mg daily) or respiratory fluoroquinolone (Levofloxacin 750mg daily). - Severe / ICU Admission: Ceftriaxone 2g daily PLUS Azithromycin 500mg IV daily, with MRSA coverage (Vancomycin) if risk factors are present.",
        "hypothesis": "Severe pneumonia admitted to ICU is treated with intravenous Ceftriaxone 2g daily combined with Azithromycin 500mg daily.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C07",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "- Outpatient / Low Risk: Amoxicillin 1g TID orally or Doxycycline 100mg BID. - Inpatient Non-Severe CAP: Intravenous Beta-lactam (Ceftriaxone 1g-2g daily or Ampicillin-Sulbactam 1.5g Q6H) PLUS Macrolide (Azithromycin 500mg daily) or respiratory fluoroquinolone (Levofloxacin 750mg daily). - Severe / ICU Admission: Ceftriaxone 2g daily PLUS Azithromycin 500mg IV daily, with MRSA coverage (Vancomycin) if risk factors are present.",
        "hypothesis": "Oral amoxicillin is contraindicated for outpatient low-risk community-acquired pneumonia.",
        "ground_truth_label": "Contradiction"
    },
    {
        "id": "C08",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "- Outpatient / Low Risk: Amoxicillin 1g TID orally or Doxycycline 100mg BID. - Inpatient Non-Severe CAP: Intravenous Beta-lactam (Ceftriaxone 1g-2g daily or Ampicillin-Sulbactam 1.5g Q6H) PLUS Macrolide (Azithromycin 500mg daily) or respiratory fluoroquinolone (Levofloxacin 750mg daily). - Severe / ICU Admission: Ceftriaxone 2g daily PLUS Azithromycin 500mg IV daily, with MRSA coverage (Vancomycin) if risk factors are present.",
        "hypothesis": "All outpatients diagnosed with low-risk CAP should be administered intravenous meropenem immediately.",
        "ground_truth_label": "Neutral"
    },
    {
        "id": "C09",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "- Confusion (mental status) - Urea > 7 mmol/L (BUN > 19 mg/dL) - Respiratory rate >= 30 breaths/min - Blood pressure (Systolic < 90 mmHg or Diastolic <= 60 mmHg) - Age >= 65 years Score 0-1: Low risk (Outpatient management suitable). Score 2: Moderate risk (Consider short inpatient admission). Score >= 3: High risk (Urgent inpatient admission, assess for ICU care).",
        "hypothesis": "A CURB-65 score of 3 or higher designates high risk and mandates urgent inpatient admission with ICU assessment.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C10",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "- Confusion (mental status) - Urea > 7 mmol/L (BUN > 19 mg/dL) - Respiratory rate >= 30 breaths/min - Blood pressure (Systolic < 90 mmHg or Diastolic <= 60 mmHg) - Age >= 65 years Score 0-1: Low risk (Outpatient management suitable). Score 2: Moderate risk (Consider short inpatient admission). Score >= 3: High risk (Urgent inpatient admission, assess for ICU care).",
        "hypothesis": "A CURB-65 score of 3 or greater indicates low risk suitable for routine outpatient therapy.",
        "ground_truth_label": "Contradiction"
    },
    {
        "id": "C11",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "- Confusion (mental status) - Urea > 7 mmol/L (BUN > 19 mg/dL) - Respiratory rate >= 30 breaths/min - Blood pressure (Systolic < 90 mmHg or Diastolic <= 60 mmHg) - Age >= 65 years Score 0-1: Low risk (Outpatient management suitable). Score 2: Moderate risk (Consider short inpatient admission). Score >= 3: High risk (Urgent inpatient admission, assess for ICU care).",
        "hypothesis": "A platelet count below 100,000 is an explicit component of the CURB-65 scoring criteria.",
        "ground_truth_label": "Neutral"
    },
    {
        "id": "C12",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "Afebrile for at least 48 hours, normalized heart rate (<100 bpm), respiratory rate (<24 bpm), oxygen saturation >= 92% on room air, and ability to maintain oral intake.",
        "hypothesis": "Discharge stability requires the patient to be afebrile for 48 hours and have room air oxygen saturation of at least 92%.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C13",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "Afebrile for at least 48 hours, normalized heart rate (<100 bpm), respiratory rate (<24 bpm), oxygen saturation >= 92% on room air, and ability to maintain oral intake.",
        "hypothesis": "Hospital discharge is safe when the patient remains persistently febrile with room air oxygen saturation below 85%.",
        "ground_truth_label": "Contradiction"
    },
    {
        "id": "C14",
        "doc": "Hospital_Guideline_Pneumonia.pdf",
        "premise": "Afebrile for at least 48 hours, normalized heart rate (<100 bpm), respiratory rate (<24 bpm), oxygen saturation >= 92% on room air, and ability to maintain oral intake.",
        "hypothesis": "A six-minute walk test distance exceeding 500 meters is an essential requirement for hospital discharge.",
        "ground_truth_label": "Neutral"
    },

    # ----------------- DOC 2: TUBERCULOSIS GUIDELINE -----------------
    {
        "id": "C15",
        "doc": "Hospital_Guideline_Tuberculosis.pdf",
        "premise": "Suspect active pulmonary tuberculosis in any patient with: - Persistent unexplained cough lasting >= 2 weeks - Unexplained weight loss, night sweats, or low-grade evening fever - Hemoptysis (coughing up blood) - Chest radiography showing apical or upper lobe cavitary lesions or nodular infiltrates.",
        "hypothesis": "Active pulmonary tuberculosis should be suspected in patients presenting with persistent unexplained cough lasting at least 2 weeks and hemoptysis.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C16",
        "doc": "Hospital_Guideline_Tuberculosis.pdf",
        "premise": "Suspect active pulmonary tuberculosis in any patient with: - Persistent unexplained cough lasting >= 2 weeks - Unexplained weight loss, night sweats, or low-grade evening fever - Hemoptysis (coughing up blood) - Chest radiography showing apical or upper lobe cavitary lesions or nodular infiltrates.",
        "hypothesis": "Apical or upper lobe cavitary lesions observed on chest radiography warrant clinical suspicion of pulmonary TB.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C17",
        "doc": "Hospital_Guideline_Tuberculosis.pdf",
        "premise": "Suspect active pulmonary tuberculosis in any patient with: - Persistent unexplained cough lasting >= 2 weeks - Unexplained weight loss, night sweats, or low-grade evening fever - Hemoptysis (coughing up blood) - Chest radiography showing apical or upper lobe cavitary lesions or nodular infiltrates.",
        "hypothesis": "Persistent cough lasting longer than two weeks is contraindicated for diagnosing active pulmonary tuberculosis.",
        "ground_truth_label": "Contradiction"
    },
    {
        "id": "C18",
        "doc": "Hospital_Guideline_Tuberculosis.pdf",
        "premise": "1. Sputum Examination: Collect two sputum specimens (one spot, one early morning) for Acid-Fast Bacilli (AFB) Ziehl-Neelsen stain and rapid molecular testing (GeneXpert MTB/RIF). 2. Molecular Testing: GeneXpert MTB/RIF provides simultaneous detection of Mycobacterium tuberculosis and rifampicin resistance within 2 hours. 3. Culture Confirmation: Liquid culture (MGIT) is the gold standard for definitive diagnosis and comprehensive drug-susceptibility testing (DST).",
        "hypothesis": "GeneXpert MTB/RIF simultaneously detects Mycobacterium tuberculosis and rifampicin resistance within 2 hours.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C19",
        "doc": "Hospital_Guideline_Tuberculosis.pdf",
        "premise": "1. Sputum Examination: Collect two sputum specimens (one spot, one early morning) for Acid-Fast Bacilli (AFB) Ziehl-Neelsen stain and rapid molecular testing (GeneXpert MTB/RIF). 2. Molecular Testing: GeneXpert MTB/RIF provides simultaneous detection of Mycobacterium tuberculosis and rifampicin resistance within 2 hours. 3. Culture Confirmation: Liquid culture (MGIT) is the gold standard for definitive diagnosis and comprehensive drug-susceptibility testing (DST).",
        "hypothesis": "Liquid culture using MGIT is the gold standard for definitive diagnosis of tuberculosis and drug susceptibility testing.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C20",
        "doc": "Hospital_Guideline_Tuberculosis.pdf",
        "premise": "1. Sputum Examination: Collect two sputum specimens (one spot, one early morning) for Acid-Fast Bacilli (AFB) Ziehl-Neelsen stain and rapid molecular testing (GeneXpert MTB/RIF). 2. Molecular Testing: GeneXpert MTB/RIF provides simultaneous detection of Mycobacterium tuberculosis and rifampicin resistance within 2 hours. 3. Culture Confirmation: Liquid culture (MGIT) is the gold standard for definitive diagnosis and comprehensive drug-susceptibility testing (DST).",
        "hypothesis": "GeneXpert MTB/RIF does not provide simultaneous detection of rifampicin resistance.",
        "ground_truth_label": "Contradiction"
    },
    {
        "id": "C21",
        "doc": "Hospital_Guideline_Tuberculosis.pdf",
        "premise": "1. Sputum Examination: Collect two sputum specimens (one spot, one early morning) for Acid-Fast Bacilli (AFB) Ziehl-Neelsen stain and rapid molecular testing (GeneXpert MTB/RIF). 2. Molecular Testing: GeneXpert MTB/RIF provides simultaneous detection of Mycobacterium tuberculosis and rifampicin resistance within 2 hours. 3. Culture Confirmation: Liquid culture (MGIT) is the gold standard for definitive diagnosis and comprehensive drug-susceptibility testing (DST).",
        "hypothesis": "Stool antigen rapid testing serves as the primary screening tool for active pulmonary tuberculosis.",
        "ground_truth_label": "Neutral"
    },
    {
        "id": "C22",
        "doc": "Hospital_Guideline_Tuberculosis.pdf",
        "premise": "Patients with suspected or confirmed infectious pulmonary TB must be placed in a negative pressure airborne infection isolation room (AIIR) until three consecutive negative sputum smears are obtained.",
        "hypothesis": "Patients with infectious pulmonary TB must stay in a negative pressure isolation room until three negative sputum smears are documented.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C23",
        "doc": "Hospital_Guideline_Tuberculosis.pdf",
        "premise": "Patients with suspected or confirmed infectious pulmonary TB must be placed in a negative pressure airborne infection isolation room (AIIR) until three consecutive negative sputum smears are obtained.",
        "hypothesis": "Patients with confirmed infectious pulmonary TB do not require negative pressure airborne isolation.",
        "ground_truth_label": "Contradiction"
    },

    # ----------------- DOC 4: DIABETES TEXTBOOK -----------------
    {
        "id": "C24",
        "doc": "Diabetes_Textbook.pdf",
        "premise": "1. Diabetic Ketoacidosis (DKA): Characterized by absolute insulin deficiency, severe hyperglycemia (>250 mg/dL), metabolic acidosis (pH < 7.30, serum bicarbonate < 18 mEq/L), and elevated serum/urine ketone bodies. Key clinical signs include Kussmaul respirations, dehydration, acetone breath odor, and altered mental status.",
        "hypothesis": "Diagnostic laboratory features of DKA include severe hyperglycemia over 250 mg/dL, arterial pH below 7.30, and serum bicarbonate under 18 mEq/L.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C25",
        "doc": "Diabetes_Textbook.pdf",
        "premise": "1. Diabetic Ketoacidosis (DKA): Characterized by absolute insulin deficiency, severe hyperglycemia (>250 mg/dL), metabolic acidosis (pH < 7.30, serum bicarbonate < 18 mEq/L), and elevated serum/urine ketone bodies. Key clinical signs include Kussmaul respirations, dehydration, acetone breath odor, and altered mental status.",
        "hypothesis": "DKA clinical presentation features Kussmaul respirations, severe dehydration, and acetone breath odor.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C26",
        "doc": "Diabetes_Textbook.pdf",
        "premise": "1. Diabetic Ketoacidosis (DKA): Characterized by absolute insulin deficiency, severe hyperglycemia (>250 mg/dL), metabolic acidosis (pH < 7.30, serum bicarbonate < 18 mEq/L), and elevated serum/urine ketone bodies. Key clinical signs include Kussmaul respirations, dehydration, acetone breath odor, and altered mental status.",
        "hypothesis": "DKA is characterized by low blood glucose and increased serum bicarbonate exceeding 26 mEq/L.",
        "ground_truth_label": "Contradiction"
    },
    {
        "id": "C27",
        "doc": "Diabetes_Textbook.pdf",
        "premise": "1. Diabetic Ketoacidosis (DKA): Characterized by absolute insulin deficiency, severe hyperglycemia (>250 mg/dL), metabolic acidosis (pH < 7.30, serum bicarbonate < 18 mEq/L), and elevated serum/urine ketone bodies. Key clinical signs include Kussmaul respirations, dehydration, acetone breath odor, and altered mental status.",
        "hypothesis": "Diabetic ketoacidosis develops almost exclusively due to acute dietary zinc deficiency.",
        "ground_truth_label": "Neutral"
    },
    {
        "id": "C28",
        "doc": "Diabetes_Textbook.pdf",
        "premise": "2. Hyperosmolar Hyperglycemic State (HHS): Predominantly in Type 2 Diabetes, characterized by extreme hyperglycemia (>600 mg/dL), severe hyperosmolality (>320 mOsm/kg), and profound dehydration without significant ketoacidosis.",
        "hypothesis": "Hyperosmolar Hyperglycemic State presents with extreme hyperglycemia exceeding 600 mg/dL and hyperosmolality above 320 mOsm/kg.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C29",
        "doc": "Diabetes_Textbook.pdf",
        "premise": "2. Hyperosmolar Hyperglycemic State (HHS): Predominantly in Type 2 Diabetes, characterized by extreme hyperglycemia (>600 mg/dL), severe hyperosmolality (>320 mOsm/kg), and profound dehydration without significant ketoacidosis.",
        "hypothesis": "HHS typically presents with profound ketoacidosis and low blood glucose levels under 70 mg/dL.",
        "ground_truth_label": "Contradiction"
    },
    {
        "id": "C30",
        "doc": "Diabetes_Textbook.pdf",
        "premise": "1. Diabetic Nephropathy: Leading cause of end-stage renal disease (ESRD). Starts with persistent microalbuminuria (urinary albumin excretion 30-300 mg/day) and progresses to overt proteinuria, nodular glomerulosclerosis (Kimmelstiel-Wilson lesions), and declining GFR. First-line renoprotective management includes ACE inhibitors or ARBs.",
        "hypothesis": "Diabetic nephropathy begins with persistent microalbuminuria between 30 and 300 mg/day and is managed with ACE inhibitors or ARBs.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C31",
        "doc": "Diabetes_Textbook.pdf",
        "premise": "1. Diabetic Nephropathy: Leading cause of end-stage renal disease (ESRD). Starts with persistent microalbuminuria (urinary albumin excretion 30-300 mg/day) and progresses to overt proteinuria, nodular glomerulosclerosis (Kimmelstiel-Wilson lesions), and declining GFR. First-line renoprotective management includes ACE inhibitors or ARBs.",
        "hypothesis": "ACE inhibitors and ARBs are contraindicated for renoprotective therapy in diabetic nephropathy.",
        "ground_truth_label": "Contradiction"
    },
    {
        "id": "C32",
        "doc": "Diabetes_Textbook.pdf",
        "premise": "1. Diabetic Nephropathy: Leading cause of end-stage renal disease (ESRD). Starts with persistent microalbuminuria (urinary albumin excretion 30-300 mg/day) and progresses to overt proteinuria, nodular glomerulosclerosis (Kimmelstiel-Wilson lesions), and declining GFR. First-line renoprotective management includes ACE inhibitors or ARBs.",
        "hypothesis": "Urgent bilateral kidney transplantation is indicated immediately upon first detecting microalbuminuria.",
        "ground_truth_label": "Neutral"
    },
    {
        "id": "C33",
        "doc": "Diabetes_Textbook.pdf",
        "premise": "3. Diabetic Neuropathy: Distal symmetrical sensorimotor polyneuropathy (glove-and-stocking distribution), autonomic neuropathy (gastroparesis, postural hypotension, resting tachycardia).",
        "hypothesis": "Diabetic sensorimotor polyneuropathy presents characteristically in a distal symmetrical glove-and-stocking distribution.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C34",
        "doc": "Diabetes_Textbook.pdf",
        "premise": "3. Diabetic Neuropathy: Distal symmetrical sensorimotor polyneuropathy (glove-and-stocking distribution), autonomic neuropathy (gastroparesis, postural hypotension, resting tachycardia).",
        "hypothesis": "Diabetic neuropathy can be completely reversed within 24 hours using oral vitamin B complex alone.",
        "ground_truth_label": "Neutral"
    },

    # ----------------- DOC 5 & 6: PATIENT RAHUL -----------------
    {
        "id": "C35",
        "doc": "Blood_Report_PAT-2026-000101.pdf",
        "premise": "COMPLETE BLOOD COUNT (CBC): - Hemoglobin (Hb): 10.2 g/dL (Reference: 13.5 - 17.5 g/dL) [LOW - Mild Anemia] - Total Leukocyte Count (WBC): 14,000 /uL (Reference: 4,500 - 11,000 /uL) [ELEVATED - Leukocytosis] - Neutrophils: 82% (Reference: 40 - 70%) [ELEVATED - Neutrophilia] - Lymphocytes: 12% (Reference: 20 - 40%) [LOW] - Platelet Count: 280,000 /uL (Reference: 150,000 - 450,000 /uL) [NORMAL] INFLAMMATORY MARKERS & BIOCHEMISTRY: - C-Reactive Protein (CRP): 48.5 mg/L (Reference: < 5.0 mg/L) [ELEVATED - Significant Acute Phase Response] - Erythrocyte Sedimentation Rate (ESR): 42 mm/hr (Reference: 0 - 15 mm/hr) [ELEVATED]",
        "hypothesis": "Patient Rahul demonstrates leukocytosis with WBC 14,000/uL and a significantly elevated CRP of 48.5 mg/L.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C36",
        "doc": "Blood_Report_PAT-2026-000101.pdf",
        "premise": "COMPLETE BLOOD COUNT (CBC): - Hemoglobin (Hb): 10.2 g/dL (Reference: 13.5 - 17.5 g/dL) [LOW - Mild Anemia] - Total Leukocyte Count (WBC): 14,000 /uL (Reference: 4,500 - 11,000 /uL) [ELEVATED - Leukocytosis] - Neutrophils: 82% (Reference: 40 - 70%) [ELEVATED - Neutrophilia] - Lymphocytes: 12% (Reference: 20 - 40%) [LOW] - Platelet Count: 280,000 /uL (Reference: 150,000 - 450,000 /uL) [NORMAL] INFLAMMATORY MARKERS & BIOCHEMISTRY: - C-Reactive Protein (CRP): 48.5 mg/L (Reference: < 5.0 mg/L) [ELEVATED - Significant Acute Phase Response] - Erythrocyte Sedimentation Rate (ESR): 42 mm/hr (Reference: 0 - 15 mm/hr) [ELEVATED]",
        "hypothesis": "The patient has mild anemia with hemoglobin of 10.2 g/dL and neutropenia with low neutrophils.",
        "ground_truth_label": "Contradiction"
    },
    {
        "id": "C37",
        "doc": "Blood_Report_PAT-2026-000101.pdf",
        "premise": "The marked leukocytosis with left shift (neutrophilia) combined with significantly elevated CRP (48.5 mg/L) is strongly indicative of acute bacterial infection or active inflammatory process.",
        "hypothesis": "Laboratory interpretation indicates that leukocytosis and elevated CRP are strongly indicative of acute bacterial infection.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C38",
        "doc": "Blood_Report_PAT-2026-000101.pdf",
        "premise": "The marked leukocytosis with left shift (neutrophilia) combined with significantly elevated CRP (48.5 mg/L) is strongly indicative of acute bacterial infection or active inflammatory process.",
        "hypothesis": "Serum troponin levels were critically elevated indicating an acute anterior wall myocardial infarction.",
        "ground_truth_label": "Neutral"
    },
    {
        "id": "C39",
        "doc": "Chest_XRay_PAT-2026-000101.pdf",
        "premise": "1. LUNGS: There is a prominent airspace consolidation with patchy opacity noted in the right lower lobe. Air bronchograms are visualized within the consolidation, indicative of alveolar airspace filling. 2. The left lung field is clear without focal consolidation, pneumothorax, or vascular congestion. 3. PLEURAL SPACES: Minimal right-sided blunting of the costophrenic angle suggesting trace reactive pleural effusion.",
        "hypothesis": "Chest X-ray shows right lower lobe airspace consolidation with air bronchograms and trace reactive pleural effusion.",
        "ground_truth_label": "Supported"
    },
    {
        "id": "C40",
        "doc": "Chest_XRay_PAT-2026-000101.pdf",
        "premise": "IMPRESSION / KEY FINDINGS: Right lower lobe acute alveolar pneumonia with minimal reactive pleural effusion. RECOMMENDATION: Clinical correlation and empirical antibiotic therapy as per hospital pneumonia guidelines. Follow-up chest radiograph recommended in 4-6 weeks to ensure complete radiological clearance.",
        "hypothesis": "The radiologist confirmed right lower lobe acute alveolar pneumonia with recommendation for antibiotic therapy and follow-up in 4 to 6 weeks.",
        "ground_truth_label": "Supported"
    }
]

def run_table5_evaluation():
    print(f"Loaded {len(EVAL_CLAIMS_DATA)} clinical claim-premise pairs.")
    embedder = get_embedding_model()
    cross_encoder = get_cross_encoder_model()

    # Pre-encode all hypotheses and premises
    hyps = [item["hypothesis"] for item in EVAL_CLAIMS_DATA]
    prems = [item["premise"] for item in EVAL_CLAIMS_DATA]

    print("Computing embeddings and cross-encoder scores...")
    hyp_embeddings = embedder.encode(hyps)
    prem_embeddings = embedder.encode(prems)

    # Normalize vectors
    hyp_norm = np.linalg.norm(hyp_embeddings, axis=1, keepdims=True)
    hyp_norm[hyp_norm == 0] = 1e-9
    hyp_embeddings = hyp_embeddings / hyp_norm

    prem_norm = np.linalg.norm(prem_embeddings, axis=1, keepdims=True)
    prem_norm[prem_norm == 0] = 1e-9
    prem_embeddings = prem_embeddings / prem_norm

    # Pairwise cosine similarities
    cos_sims = np.sum(hyp_embeddings * prem_embeddings, axis=1)

    # Cross-encoder inference on (hypothesis, premise) pairs
    ce_pairs = list(zip(hyps, prems))
    ce_raw = cross_encoder.predict(ce_pairs)
    ce_probs = 1.0 / (1.0 + np.exp(-ce_raw))

    # Ground truth: 1 for Supported, 0 for Neutral/Contradiction
    y_true = [1 if item["ground_truth_label"] == "Supported" else 0 for item in EVAL_CLAIMS_DATA]

    configs = [
        "Similarity only",
        "Cross-Encoder only",
        "Similarity + CE",
        "Full NLI Validator"
    ]

    results = {}
    detailed_predictions = []

    for i, item in enumerate(EVAL_CLAIMS_DATA):
        sim = float(cos_sims[i])
        ce = float(ce_probs[i])
        prem = item["premise"]
        hyp = item["hypothesis"]

        # 1. Similarity only: sim >= 0.55
        pred_sim = 1 if sim >= 0.55 else 0

        # 2. Cross-Encoder only: ce >= 0.50
        pred_ce = 1 if ce >= 0.50 else 0

        # 3. Similarity + CE: dual threshold
        pred_sim_ce = 1 if (sim >= 0.55 or (ce >= 0.50 and sim >= 0.38)) else 0

        # 4. Full NLI Validator: Dual threshold + Polarity Contradiction Check
        is_contra, reason = check_clinical_contradiction(prem, hyp)
        if is_contra:
            pred_full = 0  # Force to Contradiction / Unsupported
        elif (sim >= 0.55 or (ce >= 0.50 and sim >= 0.38)):
            pred_full = 1
        else:
            pred_full = 0

        detailed_predictions.append({
            "id": item["id"],
            "hypothesis": hyp,
            "ground_truth": item["ground_truth_label"],
            "y_true": y_true[i],
            "cosine_sim": round(sim, 4),
            "ce_prob": round(ce, 4),
            "is_contradiction": is_contra,
            "contradiction_reason": reason,
            "pred_sim_only": pred_sim,
            "pred_ce_only": pred_ce,
            "pred_sim_ce": pred_sim_ce,
            "pred_full_nli": pred_full
        })

    def calc_p_r_f1(y_pred):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
        tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        return {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4)
        }

    results["Similarity only"] = calc_p_r_f1([d["pred_sim_only"] for d in detailed_predictions])
    results["Cross-Encoder only"] = calc_p_r_f1([d["pred_ce_only"] for d in detailed_predictions])
    results["Similarity + CE"] = calc_p_r_f1([d["pred_sim_ce"] for d in detailed_predictions])
    results["Full NLI Validator"] = calc_p_r_f1([d["pred_full_nli"] for d in detailed_predictions])

    print("\n" + "="*60)
    print("TABLE 5: CLAIM VERIFICATION PERFORMANCE (N=40 Test Pairs)")
    print("="*60)
    print(f"{'Configuration':<25} | {'Precision':<10} | {'Recall':<10} | {'F1':<10}")
    print("-" * 60)
    for cfg in configs:
        res = results[cfg]
        print(f"{cfg:<25} | {res['Precision']:<10.4f} | {res['Recall']:<10.4f} | {res['F1']:<10.4f}")

    with open("table5_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "summary": results,
            "detailed_predictions": detailed_predictions
        }, f, indent=2)

    print("\nSaved raw Table 5 results to table5_results.json")

if __name__ == "__main__":
    run_table5_evaluation()
