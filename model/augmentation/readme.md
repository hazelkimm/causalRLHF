# Data Augmentation Module

This module provides scripts for generating augmented datasets as part of the RLHF (Reinforcement Learning from Human Feedback) length bias mitigation pipeline. The augmentation process leverages GPT-based models to perform content correction and length modification on original data samples. These augmented datasets are intended to enhance the robustness and effectiveness of downstream fine-tuning and evaluation procedures.

## Script Descriptions

### `gpt_fixing_content.py`
**Objective:**  
To generate an augmented dataset in which the content of original samples is corrected or revised using GPT-based models.

**Methodology:**  
This script processes the original dataset and employs GPT to identify and rectify content-related issues or inconsistencies. The resulting outputs are compiled into a new dataset suitable for use in fine-tuning or evaluation.

### `gpt_fixing_length.py`
**Objective:**  
To produce an augmented dataset where the length of model responses is modified to address length bias.

**Methodology:**  
The script utilizes GPT to adjust the response length of each sample, either by expanding or condensing the text as required. The modified samples are saved for subsequent model training or analysis.

### `file.py`
**Objective:**  
To preprocess and convert various data files into the standardized `.jsonl` format required by the augmentation scripts.

**Methodology:**  
This utility script reads input files in multiple formats and transforms them into `.jsonl`, ensuring compatibility and consistency for downstream augmentation tasks, particularly for length modification procedures.

### `stat.py`
**Objective:**  
To analyze and report statistical properties of datasets used in the augmentation process.

**Methodology:**  
The script computes and summarizes key dataset statistics, such as distribution of response lengths and content characteristics, to facilitate data quality assessment and experimental planning.

---

## Output Files

- **`augmented_data_target_bin_full_content_fixed.jsonl`**  
  An augmented dataset in which the content of original samples has been revised via GPT-based correction. This file serves as an input for fine-tuning models to improve content quality and consistency.

- **`augmented_data_target_bin_length_fixed.jsonl`**  
  An augmented dataset with response lengths systematically modified using GPT. This output is designed for use in fine-tuning models to mitigate length bias.

---

## How to Use

1. **Generate a content-corrected augmented dataset:**  
   Execute the `gpt_fixing_content.py` script to produce a dataset with revised content suitable for fine-tuning or evaluation.

2. **Generate a length-modified augmented dataset:**  
   Execute the `gpt_fixing_length.py` script to create a dataset with adjusted response lengths for length bias mitigation.

3. **Convert and preprocess data files:**  
   Use the `file.py` utility script to transform input files into the required `.jsonl` format prior to augmentation.

4. **Analyze dataset statistics:**  
   Run the `stat.py` script to compute and review statistical information on the datasets, supporting data quality control and experimental design.
