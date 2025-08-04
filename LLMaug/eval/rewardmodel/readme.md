# Dataset Creation and Evaluation for Human Preference Models

This repository contains scripts for dataset preparation and model evaluation for human preference prediction tasks. The primary goal is to process and filter datasets based on response lengths and model outputs, and evaluate various models on the dataset to determine their performance based on human preferences.

## Overview

- **Dataset Creation**: The dataset is processed by filtering out unwanted rows based on the difference in response lengths, and only including cases where the shorter response is the winner.
- **Model Evaluation**: Multiple models are evaluated on the dataset, and the accuracy of each model is computed, including metrics for tie cases.

## Prerequisites

Ensure you have the following Python libraries installed:

- `transformers`
- `torch`
- `tiktoken`
- `datasets`
- `pandas`
- `json`
- `numpy`
- `tqdm`

You can install the necessary dependencies using the following command:

```bash
pip install -r requirements.txt
