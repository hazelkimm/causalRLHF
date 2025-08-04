# CrossEncoder Fine-Tuning and Dataset Filtering

This module applies fine-tuned CrossEncoder models to perform content- and length-based filtering of datasets. The objective is to mitigate biases inherent in Reinforcement Learning from Human Feedback (RLHF) workflows by selectively retaining data instances based on model inference scores.

## crossencoder_finetune_and_filter.py

### Objective

To fine-tune a CrossEncoder model for binary classification and subsequently apply it to filter datasets according to content and length criteria.

### Methodology

The CrossEncoder model is fine-tuned using binary cross-entropy loss (`BCEWithLogitsLoss`) on two distinct datasets: one focusing on content adjustments (`model/augmentation/augmented_data_target_bin_full_content_fixed.jsonl`) and the other on length modifications (`model/augmentation/augmented_data_target_bin_length_fixed.jsonl`). Post fine-tuning, the model performs inference-based filtering. For the content-fixed dataset, instances with CrossEncoder scores greater than or equal to 0.5 are retained, whereas for the length-fixed dataset, instances with scores below 0.5 are retained. The filtered datasets are then saved to the directories `sbert/crossencoder_filtered/filtered_content_fixed.jsonl` and `sbert/crossencoder_filtered/filtered_length_fixed.jsonl` respectively.

## crossencoder_eval.py

### Objective

To evaluate the performance and efficacy of the fine-tuned CrossEncoder model.

### Methodology

This script assesses the model’s classification accuracy and other relevant metrics on validation or test datasets to ensure the fine-tuning process yields reliable and generalizable results.

---

## Usage Instructions

### Fine-Tuning and Filtering

Execute the fine-tuning and filtering process in a single command:

```bash
python crossencoder_finetune_and_filter.py
```
