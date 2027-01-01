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

### 1. Data Augmentation ([`model/augmentation`](model/augmentation))

- **Objective**: To generate augmented datasets that correct for content inconsistencies and normalize response lengths, thereby producing balanced samples for downstream bias analysis.
- **Methodology**: Employing automated correction techniques to enhance response informativeness (content correction) and applying length normalization procedures to control response length variability.

### 2. Length Bias Detection and Mitigation ([`model/identifying`](model/identifying))

- **Objective**: To detect and verify length bias within response pairs and to generate training pairs that mitigate identified biases.
- **Methodology**: Utilizing OpenLLaMA-based labeling to quantify length-induced preference biases, followed by the synthesis of bias-mitigating pairs that counteract length bias effects, culminating in the creation of a refined fine-tuning dataset.

### 3. Evaluation ([`eval/rewardmodel`](eval/rewardmodel))

- **Objective**: To quantitatively evaluate the performance of various reward models on datasets filtered for length bias to ensure fairness and robustness.
- **Methodology**: Applying statistical evaluation metrics, including accuracy and tie rates, on length-balanced datasets to assess model efficacy.

### 4. Filtering ([`filtering`](filtering))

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

`make_dataset.py` writes the input pairs to `lc_accuracy.jsonl`. `lc_eval.py` reads that file and prints accuracy and tie rates.

---

### 3. `filtering` — Dataset Filtering Using Fine-Tuned CrossEncoder

This module addresses dataset refinement through CrossEncoder-based filtering.

- `crossencoder_finetune_and_filter.py`: Fine-tunes a CrossEncoder for binary classification and applies it to filter dataset pairs.
- `crossencoder_eval.py`: Evaluates the performance of the fine-tuned CrossEncoder on filtering tasks.

---

### 4. `mitigation/ppo` — Supervised Fine-Tuning

- [`sharegpt.py`](mitigation/ppo/sharegpt.py): Converts ShareGPT conversations to prompt–response pairs in `sharegpt.json`.
- [`sft.py`](mitigation/ppo/sft.py): Reads those pairs for supervised fine-tuning.

---

### 5. `mitigation/rewardmodel` — Reward Model Fine-Tuning and Evaluation

See the [reward-model README](mitigation/rewardmodel/readme.md) for the fine-tuning scripts and the RewardBench evaluation script.

---

### 6. `model` — Core Length Bias Mitigation Pipeline

This directory contains the principal components of the length bias mitigation pipeline, including dataset augmentation and bias identification.

- `augmentation`: Scripts for generating augmented datasets via content correction and length normalization.
- `identifying`: Tools for detecting length bias, verifying bias presence, and constructing final fine-tuning datasets.

---

## Run the length-controlled evaluation

From the repository root, install the evaluation dependencies and prepare input pairs from [Arena Human Preference 55k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k):

```sh
python -m pip install accelerate datasets numpy pandas tiktoken torch tqdm transformers
python eval/rewardmodel/make_dataset.py
```

In [`eval/rewardmodel/lc_eval.py`](eval/rewardmodel/lc_eval.py), set `model_paths` to the available reward model checkpoints. The evaluator loads each checkpoint in float16 with automatic device placement. Run it from the same working directory so it can read the generated `lc_accuracy.jsonl`:

```sh
python eval/rewardmodel/lc_eval.py
```

The augmentation and training scripts use local paths for their inputs and generated files. Review those paths before running the scripts.
