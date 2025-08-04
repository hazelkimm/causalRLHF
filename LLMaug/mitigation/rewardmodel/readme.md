# Reward Model Fine-Tuning and Evaluation

This repository provides the code for fine-tuning reward models (RM) based on **OpenLLaMA** (`openlm-research/open_llama_3b`) and a custom model (`weqweasdas/hh_rlhf_rm_open_llama_3b`). The goal is to train, fine-tune, and evaluate reward models that are used in **reinforcement learning from human feedback (RLHF)** tasks. These models utilize **pairwise ranking loss** to train on datasets that contain **chosen** and **rejected** responses based on prompts.

---

## 📦 Overview

This repository includes the following key components:

- **Fine-Tuning:** Fine-tune pre-trained models (OpenLLaMA and custom models) on pairwise ranking data using margin ranking loss.
- **Evaluation:** Evaluate the fine-tuned models using `Rewardbench` to measure the win-rate and performance of the models.
- **LoRA (Low-Rank Adapters):** Use LoRA adapters for efficient fine-tuning with reduced computational resources.

---

## 📂 Directory Structure

The directory contains the following files:

```bash
.
├── rm_tuning_openlm.py               # Script for fine-tuning OpenLM model
├── rm_tuning_openllama_3b.py         # Script for fine-tuning weqweasdas/hh_rlhf_rm_open_llama_3b using all counterfactual data
├── rm_tuning_openllama_3b_content.py # Script for fine-tuning weqweasdas/hh_rlhf_rm_open_llama_3b using content-fixed counterfactual data
├── rm_tuning_lora.py                 # Script for LoRA-based fine-tuning of weqweasdas/hh_rlhf_rm_open_llama_3b
└── rewardbench_eval.py               # Script for evaluating fine-tuned models using Rewardbench
