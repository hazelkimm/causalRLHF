# 🧮 RLHFlow: Length-Aware Data Processing & Evaluation Pipeline

This project provides a pipeline for processing the [`RLHFlow/pair_preference_model_dataset`](https://huggingface.co/datasets/RLHFlow/pair_preference_model_dataset)  
with a focus on **token-length-based binning, bias filtering**, and the construction of a **specialized evaluation set**  
for analyzing **length bias in reward models and RLHF pipelines**.

---

## 📦 Overview

- ✅ Length-based binning and distribution analysis  
- ✅ Filtering pairs with length-induced bias  
- ✅ Final clean dataset for training/reward modeling  
- ✅ Specialized eval set: *Shorter answer wins with large length gap*

---

## 1. 📊 Data Preprocessing Pipeline

### 🎯 Goal
To create a clean, length-aware dataset suitable for training or evaluating reward models by:
- Dividing data into token-length bins (quantiles)
- Filtering biased samples (e.g., longer always winning)
- Removing extreme length imbalances

### 🧩 Scripts

| Script | Description |
|--------|-------------|
| `length_binning.py` | Splits dataset into quantile bins and prints token length stats (min, max, mean, bin ranges) |
| `length_bias.py` | 3-step filtering: <br> 1) different-bin only → 2) longer wins → 3) exclude extreme pairs |
| `length_final.py` | Final refinement and saving of usable pairs (`final_dataset.pkl`) |
| `length_bias_binning.py` | Analyzes post-filtering token distribution and bin balance |

### ⚙️ Processing Stages

1. **Binning & Distribution Check**  
   → `length_binning.py`

2. **Length Gap + Winner Filtering**  
   → `length_bias.py`

3. **Final Usable Dataset Export**  
   → `length_final.py`

4. **Post-filtering Stats & Validation**  
   → `length_bias_binning.py`

### 📁 Output Artifacts
- `filtered_dataset.pkl`  
- `resampled_dataset.pkl`  
- `final_dataset.pkl`  
- Optional plots/statistics per bin

---

## 2. 🧪 Evaluation Dataset: Length Bias Assessment

### 🎯 Goal  
Construct an evaluation set where the **shorter response wins**, despite a **bin gap of ≥ 2**,  
to explicitly test for length bias in reward model scoring or preference predictions.

### 🧩 Scripts

| Script | Description |
|--------|-------------|
| `make_eval_dataset.py` | Extracts pairs from `filtered_dataset` where: <br> shorter wins **and** bin difference ≥ 2 |
| `parse_eval_dataset.py` | Converts output into clean JSONL with 4 fields: `question`, `response_a`, `response_b`, `winning` |

### ⚙️ Evaluation Set Workflow

1. **Shorter Wins + Large Bin Gap (≥2)**  
   → `make_eval_dataset.py`

2. **Field Extraction (Eval Format)**  
   → `parse_eval_dataset.py`

### 📁 Evaluation Outputs
- `final_eval_dataset.pkl`  
- `final_eval_dataset.jsonl`  
- `parse_eval_dataset.jsonl` ← **Final evaluation-ready set**

---

## 📌 Use Cases

- ✅ Reward Model training with length-balanced data  
- ✅ Evaluating model preference alignment vs. length  
- ✅ Human A/B testing, leaderboard submissions, and debiasing experiments

---

## 📂 File Tree Example

