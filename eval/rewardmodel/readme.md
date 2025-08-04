# Dataset Construction and Evaluation for Human Preference Prediction

This document details the procedures for constructing datasets and evaluating models within the context of human preference prediction tasks. The primary aim is to rigorously process datasets to mitigate length-induced biases and to systematically assess model performance in predicting human preferences.

---

## Background

Length bias is a known confounding factor in human preference datasets used for Reinforcement Learning from Human Feedback (RLHF). Responses of varying lengths can inadvertently influence preference annotations, leading to skewed model training and evaluation. Addressing this bias is critical for developing models that genuinely capture human preferences rather than superficial length-related heuristics.

---

## Overview

This repository provides scripts and methodologies for:

### Dataset Creation

**Objective:**  
To construct a dataset that minimizes length bias by including only instances where the preference aligns with the shorter response, thereby ensuring a more balanced and representative sample for model training and evaluation.

**Methodology:**  
The dataset is curated by excluding instances that do not satisfy predefined length-difference criteria between paired responses. Specifically, only cases where the shorter response is selected as the preferred output are retained, effectively controlling for length-related confounds.

### Model Evaluation

**Objective:**  
To quantitatively assess the predictive accuracy of various models in determining human preferences on the curated dataset, including evaluation metrics that account for tie scenarios.

**Methodology:**  
Multiple models are evaluated on the filtered dataset. Accuracy metrics are computed to measure alignment with human preferences, with additional analyses conducted to handle cases where models produce tied predictions.

---

## Directory Structure

```
.
├── make_dataset.py     # Script for dataset processing and exclusion of instances based on response length differences
├── lc_eval.py          # Script for systematic evaluation of models on the length-controlled dataset
└── README.md           # Documentation detailing dataset construction and evaluation procedures
```
