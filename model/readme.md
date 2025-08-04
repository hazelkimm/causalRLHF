# 📁 model

This directory contains the core components of the pipeline designed to mitigate **Length Bias in LLM responses**.  
It consists of two main parts:

- [`augmentation`](./augmentation): Augmented dataset generation and preprocessing  
- [`identifying`](./identifying): Length bias detection, labeling, validation, and final fine-tuning dataset creation

---

## 📦 Directory Overview

### 1. [`augmentation`](./augmentation)

**Purpose**:  
Generates augmented datasets by correcting the **content** or **length** of responses using GPT based on original data.

**Main Scripts**:

- `gpt_fixing_content.py`  
  → Generates content-corrected augmented data using GPT  
  → Output: `augmented_data_target_bin_full_content_fixed.jsonl`

- `gpt_fixing_length.py`  
  → Generates length-controlled augmented data using GPT  
  → Output: `augmented_data_target_bin_length_fixed.jsonl`

- `file.py`  
  → Preprocesses various source data files into `.jsonl` format

- `stat.py`  
  → Outputs statistical analysis reports of the generated datasets

---

### 2. [`identifying`](./identifying)

**Purpose**:  
Identifies and verifies **length bias in RLHF data** and creates **fine-tuning datasets to mitigate this bias**.

**Workflow Summary**:

#### 1. Detecting Length Bias & Generating Labels

- `original_LB_openllama.py`  
  → Uses the OpenLLaMA model to assign preference labels to response pairs

- `real_identify.py`  
  → Detects and analyzes **label flips** by comparing generated labels with augmented pairs

- `make_original.py`, `temp.py`  
  → Inserts metadata and tracks flip status

#### 2. Verifying and Refining Bias

- `confirmed_pairs.py`  
  → Filters and saves only **confirmed length-biased examples**

#### 3. Creating Final Fine-Tuning Dataset

- `generate_LB.py`  
  → Generates **mitigating pairs** from confirmed bias examples

- `generate_LB_length.py`  
  → Generates length-fixed augmented pairs

- `final_dataset.py`  
  → Merges and deduplicates all intermediate results to form the final training dataset

---

## 🧭 End-to-End Pipeline Flow

1. **Data Augmentation (augmentation)**  
   → Original data → GPT-based content/length correction → Augmented data

2. **Bias Detection & Labeling (identifying)**  
   → OpenLLaMA-based label assignment → Label flip analysis → Confirmed biased pairs

3. **Final Dataset Construction**  
   → Create bias-mitigating and length-fixed examples → Build final RLHF fine-tuning dataset

---

## 📂 Output Summary

| Path | Description |
|------|-------------|
| `augmentation/augmented_data_target_bin_full_content_fixed.jsonl` | Content-fixed augmented dataset |
| `augmentation/augmented_data_target_bin_length_fixed.jsonl` | Length-fixed augmented dataset |
| `identifying/intermediate/scored_with_flip.jsonl` | OpenLLaMA-labeled results |
| `identifying/intermediate/length_bias_confirmed_pairs.jsonl` | Confirmed length-biased examples |
| `identifying/output/length_bias_mitigating_pairs.jsonl` | Bias-mitigating training pairs |
| `identifying/output/final_finetuning_data.jsonl` | Final fine-tuning dataset |

---

## 🛠️ Requirements & Execution

Each script is executed in a Python environment. Required packages include:

- `transformers` (HuggingFace)
- `torch` (PyTorch)
- `openai` (if using GPT for augmentation)

Please refer to each subdirectory's README for specific usage instructions.
