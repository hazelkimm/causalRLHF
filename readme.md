# Mitigating Length Bias in RLHF through a Causal Lens

This repository provides a pipeline designed to **mitigate length bias** in large language model responses and build **reward models** for reinforcement learning from human feedback (RLHF) tasks. It includes data processing, filtering, augmentation, and evaluation steps to ensure that the resulting datasets and models are fairer and more balanced, especially regarding response lengths.

---

## 📦 Overview

The project focuses on the following main components:

- **Length Bias Mitigation**: Detecting and mitigating bias where longer responses are favored over shorter ones.
- **Reward Model Evaluation**: Evaluating various reward models using filtered and processed datasets.
- **Data Augmentation**: Correcting and augmenting datasets using GPT to ensure balanced lengths and content.

---

## 🧩 Workflow

The repository follows an end-to-end pipeline consisting of data augmentation, length bias identification, and model evaluation.

### 1. 🛠️ **Data Augmentation** (in the `augmentation` folder)
- **Content Fixing**: Corrects content in the responses to ensure they are more informative and balanced.
- **Length Fixing**: Adjusts the length of responses to create a more controlled dataset.

### 2. ⚙️ **Length Bias Detection & Mitigation** (in the `identifying` folder)
- **Bias Identification**: Detects length bias by comparing responses and generating labels using OpenLLaMA.
- **Bias Mitigation**: Generates bias-mitigating training pairs that aim to remove length bias, creating a final fine-tuning dataset.

### 3. 📊 **Evaluation** (in the `rewardmodel` folder)
- **Model Evaluation**: Evaluates the performance of different models on datasets that have been filtered for length bias.

### 4. 🔄 **Filtering** (in the `filtering` folder)
- **Fine-tuning and Filtering**: Fine-tunes a CrossEncoder model and filters the dataset using the fine-tuned model based on content and length scores.

---

## 📂 Folder Structure

The project is organized into several main folders:

### 1. **`binning`** - Length-Aware Data Processing & Evaluation Pipeline

This folder contains the scripts for processing datasets with a focus on **length-based binning** and **bias filtering**.

- **`length_binning.py`**: Splits datasets into length-based quantiles and prints length statistics.
- **`length_bias.py`**: Filters out biased pairs by checking length-induced bias and ensuring shorter responses win.
- **`length_final.py`**: Final dataset refinement and saving.
- **`length_bias_binning.py`**: Analyzes token distribution and checks balance after filtering.

**Output**:  
- `filtered_dataset.pkl`, `resampled_dataset.pkl`, `final_dataset.pkl`, optional plots/statistics per bin.

---

### 2. **`eval/rewardmodel`** - Dataset Creation and Model Evaluation

This folder is used to create datasets based on human preference predictions and evaluate the models' performance.

- **`make_dataset.py`**: Processes the dataset and filters it based on response lengths.
- **`lc_eval.py`**: Evaluates different models on the filtered dataset and calculates accuracy, including ties.

**Output**:  
- `lc_accuracy.jsonl` containing the final dataset for evaluation.

---

### 3. **`filtering`** - Filtering with Fine-tuned CrossEncoder

This folder contains scripts for filtering dataset pairs using a fine-tuned **CrossEncoder** model.

- **`crossencoder_finetune_and_filter.py`**: Fine-tunes a CrossEncoder model for binary classification and filters dataset pairs based on the model's output.
- **`crossencoder_eval.py`**: Evaluates the performance of the fine-tuned CrossEncoder model.

---

### 4. **`mitigation/ppo`** - PPO-Based Filtering and Mitigation

This folder applies **Proximal Policy Optimization (PPO)** to mitigate bias in dataset pairs and fine-tunes models based on the filtered data.

- **`crossencoder_finetune_and_filter.py`**: Fine-tunes the CrossEncoder model with binary classification and filters based on length and content.
- **`crossencoder_eval.py`**: Evaluates the fine-tuned CrossEncoder performance.

---

### 5. **`mitigation/rewardmodel`** - Reward Model Filtering and Evaluation

Similar to the PPO-based mitigation folder, this folder focuses on filtering dataset pairs for reward modeling tasks.

- **`crossencoder_finetune_and_filter.py`**: Fine-tunes the CrossEncoder model and filters pairs using the fine-tuned model.
- **`crossencoder_eval.py`**: Evaluates the performance of the CrossEncoder model after fine-tuning.

---

### 6. **`model`** - Core Length Bias Mitigation Pipeline

This folder contains the core components of the length bias mitigation pipeline. It handles dataset augmentation, length bias identification, and final fine-tuning dataset creation.

**Subfolders**:
- **`augmentation`**: Generates augmented datasets by fixing the **content** or **length** of the responses.
- **`identifying`**: Detects and verifies length bias and creates the final training dataset for fine-tuning.

---

## 📂 Output Summary

| Path | Description |
|------|-------------|
| `augmentation/augmented_data_target_bin_full_content_fixed.jsonl` | Content-fixed augmented dataset |
| `augmentation/augmented_data_target_bin_length_fixed.jsonl` | Length-fixed augmented dataset |
| `identifying/intermediate/scored_with_flip.jsonl` | OpenLLaMA-labeled dataset |
| `identifying/intermediate/length_bias_confirmed_pairs.jsonl` | Confirmed length-biased pairs |
| `identifying/output/length_bias_mitigating_pairs.jsonl` | Bias-mitigating pairs for fine-tuning |
| `identifying/output/final_finetuning_data.jsonl` | Final fine-tuning dataset |

---

## 🛠️ Requirements & Setup

To run the scripts, make sure to have the following Python packages installed:

- `transformers`
- `torch`
- `tiktoken`
- `datasets`
- `pandas`
- `json`
- `numpy`
- `tqdm`



