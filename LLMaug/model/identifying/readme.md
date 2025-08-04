# model/identifying

This directory contains the full pipeline for **identifying, labeling, validating length bias in RLHF data**, and constructing the **final fine-tuning dataset**.

---

## 🚧 Key Scripts & Workflow

### 1. Label Generation & Bias Identification

#### **`original_LB_openllama.py`**
- **Function:**  
  - Uses the OpenLLaMA model to assign **preference labels** to each response pair in the dataset  
  - Output: `intermediate/scored_with_flip.jsonl`

#### **`real_identify.py`**
- **Function:**  
  - Compares GPT-augmented pairs with OpenLLaMA labels  
  - Determines whether the original label has been **flipped** (i.e., disagreeing preference)  
  - Outputs:
    - Flip stats: `intermediate/flip_analysis_openllama.json`  
    - Histogram: `intermediate/flip_analysis_openllama.png`

#### **`make_original.py`**
- **Function:**  
  - Adds an `original_response` field to entries where a flip was detected  
  - Used for traceability and downstream analysis

#### **`temp.py`**
- **Function:**  
  - Adds fields like `original_winning` and `response_type`  
  - Mostly used during `generate_LB.py` processing

---

### 2. Confirming Length Bias Examples

#### **`confirmed_pairs.py`**
- **Function:**  
  - Filters and stores only examples with **confirmed length bias**  
  - Output: `identifying/intermediate/length_bias_confirmed_pairs.jsonl`

---

### 3. Final Dataset Generation

#### **`generate_LB.py`**
- **Function:**  
  - Generates **bias-mitigating training pairs** from confirmed length bias examples  
  - Output: `identifying/output/length_bias_mitigating_pairs.jsonl`

#### **`generate_LB_length.py`**
- **Function:**  
  - Generates **length-fixed augmented pairs**  
  - Output: `identifying/output/length_fixed_augmented_pairs.jsonl`

#### **`final_dataset.py`**
- **Function:**  
  - Merges datasets from previous stages, removes duplicates, and finalizes the **fine-tuning dataset**  
  - Output: `identifying/output/final_finetuning_data.jsonl`

---

## 🔄 Overall Data Processing Flow

1. **Generate labels with OpenLLaMA and detect flips**  
   → `original_LB_openllama.py` → `real_identify.py` → `make_original.py` / `temp.py`

2. **Confirm pairs with verified length bias**  
   → `confirmed_pairs.py`

3. **Create bias-mitigating & length-fixed examples + finalize dataset**  
   → `generate_LB.py`, `generate_LB_length.py`, `final_dataset.py`
