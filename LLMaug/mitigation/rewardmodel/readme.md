# Reward Model Fine-Tuning and Evaluation

This repository contains code for fine-tuning reward models (RM) based on openlm-research/open_llama_3b and weqweasdas/hh_rlhf_rm_open_llama_3b. The primary goal is to train, fine-tune, and evaluate reward models for use in reinforcement learning from human feedback (RLHF) tasks. The models utilize pairwise ranking loss to train on datasets that contain chosen and rejected responses based on prompts.

## Overview

- **Fine-Tuning:** Fine-tune pre-trained models (OpenLLaMA and custom models) on pairwise ranking data using margin ranking loss.
- **Evaluation:** Evaluate the models using `Rewardbench` to measure the win-rate and performance of the fine-tuned models.
- **LoRA (Low-Rank Adapters):** Use LoRA adapters for efficient fine-tuning of the models with reduced computational resources.
  
## Directory Structure

```bash
.
├── rm_tuning_openlm.py         # Script for fine-tuning OpenLM model
├── rm_tuning_openllama_3b.py   # Script for fine-tuning weqweasdas/hh_rlhf_rm_open_llama_3b using all of counterfactual data
├── rm_tuning_openllama_3b_content.py   # Script for fine-tuning weqweasdas/hh_rlhf_rm_open_llama_3b using content fixing version of counterfactual data
├── rm_tuning_lora.py           # Script for LoRA-based fine-tuning weqweasdas/hh_rlhf_rm_open_llama_3b
└── README.md                   # rewardbench_eval.py         # Script for evaluating fine-tuned models using Rewardbench

