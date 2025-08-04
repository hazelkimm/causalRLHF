# Length-Aware Data Processing and Evaluation Pipeline

This repository presents a comprehensive pipeline for processing the [`RLHFlow/pair_preference_model_dataset`](https://huggingface.co/datasets/RLHFlow/pair_preference_model_dataset), emphasizing token-length-based data partitioning, bias mitigation, and the construction of a specialized evaluation dataset. The pipeline is designed to facilitate rigorous analysis of length bias in reward modeling and reinforcement learning from human feedback (RLHF) frameworks.

---

## Overview

### Objective
To develop a systematic approach for managing length-induced biases in preference datasets, enabling robust training and evaluation of reward models.

### Methodology
- Partitioning data into quantile-based token-length bins to analyze distributional characteristics.
- Applying filtering criteria to remove pairs exhibiting length-induced preference biases.
- Generating a clean, balanced dataset suitable for downstream reward modeling.
- Constructing a specialized evaluation set to explicitly assess length bias impacts.

---

## Data Preprocessing Pipeline

### Objective
To produce a length-aware, debiased dataset that supports reliable reward model training and evaluation.

### Methodology
The pipeline consists of the following sequential stages:

1. **Length-Based Data Partitioning and Distribution Analysis**  
   Data is partitioned into quantile bins based on token length. Statistical summaries including minimum, maximum, mean, and bin ranges are reported to characterize the distribution.

2. **Length Gap and Preference Filtering**  
   A three-step filtering process is applied:
   - Retain only pairs from different length bins.
   - Select pairs where the longer response is the preferred response.
   - Exclude pairs exhibiting extreme length imbalances.

3. **Final Dataset Refinement and Export**  
   The filtered dataset is further refined and saved as `final_dataset.pkl` for subsequent use.

4. **Post-Filtering Statistical Validation**  
   Token distribution and bin balance are analyzed post-filtering to ensure dataset quality and representativeness.

### Scripts

| Script                  | Description                                                                                      |
|-------------------------|------------------------------------------------------------------------------------------------|
| `length_binning.py`     | Partitions the dataset into token-length quantile bins and reports token length statistics.     |
| `length_bias.py`        | Implements a three-stage filtering pipeline to remove length-induced preference biases.         |
| `length_final.py`       | Performs final dataset refinement and exports the cleaned pairwise preference data.             |
| `length_bias_binning.py`| Analyzes token distributions and bin balance after filtering to validate dataset integrity.     |

### Output Artifacts
- `filtered_dataset.pkl`  
- `resampled_dataset.pkl`  
- `final_dataset.pkl`  
- Optional visualizations and statistical summaries per bin

---

## Evaluation Dataset: Length Bias Assessment

### Objective
To construct an evaluation dataset explicitly designed to assess length bias by selecting pairs where the shorter response is preferred despite a substantial length difference.

### Methodology
- Extract pairs from the filtered dataset where the preferred response is shorter and the token-length bin difference is at least two.
- Convert the extracted pairs into a structured JSONL format containing the fields: `question`, `response_a`, `response_b`, and `preferred_response`.

### Scripts

| Script                  | Description                                                                                      |
|-------------------------|------------------------------------------------------------------------------------------------|
| `make_eval_dataset.py`  | Extracts pairs with shorter preferred responses and a minimum bin difference of two from the filtered dataset. |
| `parse_eval_dataset.py` | Converts the extracted pairs into a clean JSONL format with standardized fields for evaluation.  |

### Evaluation Outputs
- `final_eval_dataset.pkl`  
- `final_eval_dataset.jsonl`  
- `parse_eval_dataset.jsonl` (final evaluation-ready dataset)

---

## Use Cases

- Facilitating reward model training with length-balanced datasets to mitigate bias.
- Evaluating model preference alignment with respect to response length.
- Supporting human A/B testing, leaderboard submissions, and debiasing experiments in RLHF research.

