# Reward Model Fine-Tuning and Evaluation for RLHF

This module provides a collection of scripts designed for the fine-tuning and evaluation of reward models aimed at mitigating biases in Reinforcement Learning from Human Feedback (RLHF). The models employed include the OpenLLaMA architecture (`openlm-research/open_llama_3b`) and a custom variant (`weqweasdas/hh_rlhf_rm_open_llama_3b`). These reward models are trained using pairwise ranking loss on datasets comprising prompts paired with chosen and rejected responses, facilitating improved alignment with human preferences.

---

## Overview

### Fine-Tuning

**Objective:**  
To adapt pre-trained reward models to better capture human preferences by leveraging pairwise ranking data, thereby enhancing their effectiveness in RLHF contexts.

**Methodology:**  
Fine-tuning is performed using margin ranking loss on datasets containing paired examples of preferred and non-preferred responses. This process refines model parameters to increase the likelihood of assigning higher scores to preferred outputs.

### Evaluation

**Objective:**  
To quantitatively assess the performance of fine-tuned reward models in ranking responses according to human preference criteria.

**Methodology:**  
Evaluation is conducted using the Rewardbench framework, which measures model win-rates and comparative performance metrics across benchmark datasets, providing standardized assessment of model improvements.

### LoRA (Low-Rank Adapters)

**Objective:**  
To enable efficient fine-tuning of large-scale reward models with reduced computational overhead and parameter updates.

**Methodology:**  
LoRA adapters are integrated into the base models, allowing low-rank parameter updates during fine-tuning. This approach maintains model capacity while significantly lowering resource requirements.

---

## Directory Structure

The repository includes the following scripts:

- `rm_tuning_openlm.py`  
  Script for fine-tuning the OpenLLaMA base model using pairwise ranking data.

- `rm_tuning_openllama_3b.py`  
  Script for fine-tuning the custom `weqweasdas/hh_rlhf_rm_open_llama_3b` model on the full counterfactual dataset.

- `rm_tuning_openllama_3b_content.py`  
  Script for fine-tuning the custom model using a subset of counterfactual data with content corrections.

- `rm_tuning_lora.py`  
  Script implementing LoRA-based fine-tuning for the custom reward model to optimize training efficiency.

- `rewardbench_eval.py`  
  Script for evaluating fine-tuned reward models utilizing the Rewardbench benchmarking suite.
