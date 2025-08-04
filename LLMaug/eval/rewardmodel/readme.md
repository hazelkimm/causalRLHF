# Dataset Creation and Evaluation for Human Preference Models

This repository provides scripts for dataset preparation and model evaluation for **human preference prediction tasks**. The main objective is to process and filter datasets based on **response lengths** and **model outputs**, as well as evaluate various models on these datasets to determine their performance based on human preferences.

---

## 📦 Overview

This repository includes the following key components:

- **Dataset Creation**: The dataset is processed by filtering out unwanted rows based on the difference in response lengths. It only includes cases where the shorter response is the winner.
- **Model Evaluation**: Multiple models are evaluated on the dataset, and the accuracy of each model is computed, including metrics for tie cases.

---

## 📂 Directory Structure

```bash
.
├── make_dataset.py     # Script for processing and filtering the dataset based on response lengths
├── lc_eval.py          # Script for evaluating different models on the filtered dataset
└── README.md           # Documentation for the repository
