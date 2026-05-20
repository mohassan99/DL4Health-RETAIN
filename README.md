# RETAIN: Reverse-Time Attention for Sequential EHR Prediction

PyTorch implementation of the RETAIN architecture (Choi et al., 2016) for sequential clinical event prediction over longitudinal patient visit histories.

**[View Notebook](HW4_RETAIN.ipynb)** · Part of [DL4Health](https://github.com/mohassan99/DL4Health) · CS 598, UIUC MCS-DS

---

## What this demonstrates

RETAIN predicts clinical outcomes (here: heart failure) from sequences of ICD diagnosis codes across multiple patient visits. The architecture is built for **interpretability** — a critical requirement for production healthcare ML — because it produces visit-level and code-level attention weights that explain which visits and diagnoses drove each prediction.

### Architecture

**Input:** patient visit histories as sequences of ICD-9 diagnosis code sets (variable length, variable number of codes per visit), synthesized from MIMIC-III.

**Five-step forward pass:**
1. **Embedding** — map diagnosis codes to dense vectors; sum embeddings within each visit
2. **RNN-α (GRU)** — run in reverse time over visit sequence; output drives visit-level attention
3. **RNN-β (GRU)** — run in reverse time over visit sequence; output drives code-level attention
4. **Dual attention sum** — α (scalar per visit) weights visit importance; β (vector per visit) weights feature importance within visits; context vector = Σ αᵢ · βᵢ · embeddingᵢ
5. **Linear + Sigmoid** — binary prediction (heart failure: yes/no)

### Key implementation details
- Reverse-time processing: both GRUs process visits in reverse chronological order, capturing recency effects
- Sequence masking: variable-length visit histories handled via padding masks applied at both the code level (within visits) and visit level (across the timeline)
- Dual attention gives RETAIN two levels of interpretability: which visits mattered, and which diagnoses within those visits drove the prediction
- Evaluation: precision, recall, F1, and ROC-AUC reported per epoch; hyperparameter sensitivity analysis across learning rate × embedding dimension grid

---

## Relevance to healthcare payer ML

| Payer use case | How RETAIN applies |
|---|---|
| **Member risk scoring** | Predict high-cost members from longitudinal claims/encounter sequences |
| **Readmission prediction** | Predict 30/90-day readmission from visit sequence of ICD codes |
| **Prior auth triage** | Identify members whose diagnosis history predicts high-cost procedures |
| **HEDIS/STARS measure prediction** | Predict which members will miss quality measures based on care gap history |
| **Claims-based predictive modeling** | General framework for any binary outcome predicted from sequential ICD/CPT codes |

RETAIN's interpretability (attention weights → explainable predictions) makes it compatible with payer regulatory requirements for model explainability in coverage decisions.

---

## Skills demonstrated
`PyTorch` · `GRU` · `Attention Mechanisms` · `EHR Sequence Modeling` · `ICD Coding` · `Sequence Masking` · `Binary Classification` · `BCELoss` · `Model Validation` · `Cross-Validation` · `Precision / Recall / F1 / ROC-AUC` · `Hyperparameter Tuning` · `MIMIC-III`

## Dataset
Synthesized from [MIMIC-III](https://mimic.physionet.org/) — 1,000 patients, 619 unique ICD-9 codes, binary heart failure label.

## Course
CS 598 — Deep Learning for Healthcare · University of Illinois Urbana-Champaign · MCS-DS (School of Engineering)
