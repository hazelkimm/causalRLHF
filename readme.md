<div align="center">

# Mitigating Length Bias in RLHF through a Causal Lens

Hyeonji Kim, Sujeong Oh, Sanghack Lee

### [Paper](https://arxiv.org/pdf/2511.12573) | [Code](https://github.com/hazelkimm/causalRLHF)
</div>

---

This repository presents a comprehensive experimental framework designed to mitigate length bias in large language model (LLM) responses within reinforcement learning from human feedback (RLHF) paradigms. The framework integrates bias detection, dataset augmentation, and rigorous model evaluation to construct reward models that are more equitable and robust with respect to response length variations. The pipeline encompasses data processing, bias identification, augmentation, filtering, and evaluation stages, collectively facilitating the development of length-bias-aware RLHF systems.

---

## Background

Length bias in large language models refers to the systematic preference for longer responses during model training and evaluation, which can adversely affect the fairness and reliability of reward models in RLHF settings. Such bias may lead to suboptimal policy learning, where models disproportionately favor verbose outputs irrespective of content quality. Addressing length bias is therefore critical to ensure that reward models accurately reflect human preferences and avoid conflating response length with informativeness or correctness. This work situates length bias mitigation within a causal inference framework, enabling principled identification and correction of length-induced confounding effects in RLHF datasets.

---

## Overview

This work is structured around the following principal components:

- **Length Bias Detection and Quantification**: Systematic identification and measurement of length bias in LLM-generated response pairs.
- **Dataset Augmentation and Correction**: Generation of augmented datasets through content correction and length normalization to balance response distributions.
- **Bias Mitigation via Training Data Refinement**: Construction of bias-mitigating training pairs to enable fine-tuning of reward models with reduced length bias.
- **Comprehensive Model Evaluation**: Empirical assessment of reward models on length-balanced datasets to validate mitigation efficacy.

---

## Workflow

The pipeline proceeds through a sequence of methodologically rigorous stages, each with clearly defined objectives and methodologies:

<div align="center">
    <img src="figures/pipeline_overview.png" alt="pipeline" >
</div>

### 1. Data Augmentation (Implemented in the `augmentation` directory)

- **Objective**: To generate augmented datasets that correct for content inconsistencies and normalize response lengths, thereby producing balanced samples for downstream bias analysis.
- **Methodology**: Employing automated correction techniques to enhance response informativeness (content correction) and applying length normalization procedures to control response length variability.

### 2. Length Bias Detection and Mitigation (Implemented in the `identifying` directory)

- **Objective**: To detect and verify length bias within response pairs and to generate training pairs that mitigate identified biases.
- **Methodology**: Utilizing OpenLLaMA-based labeling to quantify length-induced preference biases, followed by the synthesis of bias-mitigating pairs that counteract length bias effects, culminating in the creation of a refined fine-tuning dataset.

### 3. Evaluation (Implemented in the `rewardmodel` directory)

- **Objective**: To quantitatively evaluate the performance of various reward models on datasets filtered for length bias to ensure fairness and robustness.
- **Methodology**: Applying statistical evaluation metrics, including accuracy and tie rates, on length-balanced datasets to assess model efficacy.

### 4. Filtering (Implemented in the `filtering` directory)

- **Objective**: To refine datasets by filtering response pairs based on content quality and length attributes using fine-tuned CrossEncoder models.
- **Methodology**: Fine-tuning a CrossEncoder for binary classification tasks and applying it to filter dataset pairs, thereby improving dataset quality and reducing bias.

---

## Folder Structure

The repository is organized into modular components to facilitate reproducibility and extensibility:

### 1. `binning` — Length-Aware Data Processing and Evaluation Pipeline

This module contains scripts dedicated to length-based data binning and bias filtering.

- `length_binning.py`: Segments datasets into length-based quantiles and computes length distribution statistics.
- `length_bias.py`: Filters out response pairs exhibiting length-induced bias, ensuring shorter responses are preferred when appropriate.
- `length_final.py`: Performs final dataset refinement and serialization.
- `length_bias_binning.py`: Analyzes token distribution and validates balance post-filtering.

**Outputs**: Filtered and resampled datasets alongside statistical summaries and visualizations per length bin.

---

### 2. `eval/rewardmodel` — Dataset Construction and Reward Model Evaluation

This module facilitates the creation of evaluation datasets and the assessment of reward model performance.

- `make_dataset.py`: Processes and filters datasets based on response length criteria.
- `lc_eval.py`: Conducts comprehensive evaluation of reward models, reporting accuracy and tie metrics.

**Outputs**: Evaluation datasets and performance metrics (e.g., `lc_accuracy.jsonl`).

---

### 3. `filtering` — Dataset Filtering Using Fine-Tuned CrossEncoder

This module addresses dataset refinement through CrossEncoder-based filtering.

- `crossencoder_finetune_and_filter.py`: Fine-tunes a CrossEncoder for binary classification and applies it to filter dataset pairs.
- `crossencoder_eval.py`: Evaluates the performance of the fine-tuned CrossEncoder on filtering tasks.

---

### 4. `mitigation/ppo` — PPO-Based Bias Mitigation and Filtering

This directory implements Proximal Policy Optimization (PPO) techniques for bias mitigation.

- `crossencoder_finetune_and_filter.py`: Fine-tunes CrossEncoder models and filters datasets based on length and content attributes.
- `crossencoder_eval.py`: Provides evaluation metrics for the fine-tuned CrossEncoder.

---

### 5. `mitigation/rewardmodel` — Reward Model Filtering and Evaluation

Focused on reward modeling, this module applies CrossEncoder-based filtering and evaluation.

- `crossencoder_finetune_and_filter.py`: Fine-tunes CrossEncoder models and filters dataset pairs accordingly.
- `crossencoder_eval.py`: Evaluates CrossEncoder performance post fine-tuning.

---

### 6. `model` — Core Length Bias Mitigation Pipeline

This directory contains the principal components of the length bias mitigation pipeline, including dataset augmentation and bias identification.

- `augmentation`: Scripts for generating augmented datasets via content correction and length normalization.
- `identifying`: Tools for detecting length bias, verifying bias presence, and constructing final fine-tuning datasets.

---

## Output Summary

| File Path | Purpose and Potential Application |
|-----------|-----------------------------------|
| `augmentation/augmented_data_target_bin_full_content_fixed.jsonl` | Content-corrected augmented datasets; suitable for training models with enhanced response informativeness. |
| `augmentation/augmented_data_target_bin_length_fixed.jsonl` | Length-normalized augmented datasets; effective for controlling length variation in training data. |
| `identifying/intermediate/scored_with_flip.jsonl` | Dataset labeled with OpenLLaMA scores including flipped labels; used for bias quantification and analysis. |
| `identifying/intermediate/length_bias_confirmed_pairs.jsonl` | Confirmed length-biased pairs; facilitates targeted bias mitigation strategies. |
| `identifying/output/length_bias_mitigating_pairs.jsonl` | Bias-mitigating training pairs; used for fine-tuning reward models. |
| `identifying/output/final_finetuning_data.jsonl` | Final refined dataset for bias-reduced reward model fine-tuning. |

---

## Requirements and Setup

The following Python packages are required to execute the pipeline scripts:

- `transformers`
- `torch`
- `tiktoken`
- `datasets`
- `pandas`
- `json`
- `numpy`
- `tqdm`