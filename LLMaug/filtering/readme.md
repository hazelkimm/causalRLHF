## ⚙️ Function Overview

### `crossencoder_finetune_and_filter.py`

- Fine-tunes a CrossEncoder model using binary classification (`BCEWithLogitsLoss`) on:
  - `model/augmentation/augmented_data_target_bin_full_content_fixed.jsonl` (content-fixed)
  - `model/augmentation/augmented_data_target_bin_length_fixed.jsonl` (length-fixed)

- Performs inference-based filtering using the fine-tuned model:
  - **Content-fixed**: keeps samples with CrossEncoder score **≥ 0.5**
  - **Length-fixed**: keeps samples with CrossEncoder score **< 0.5**

- Saves the filtered results to:
  - `sbert/crossencoder_filtered/filtered_content_fixed.jsonl`
  - `sbert/crossencoder_filtered/filtered_length_fixed.jsonl`

---

### `crossencoder_eval.py`

- Evaluates the performance of the fine-tuned CrossEncoder model.

---

## 🚀 How to Run

### 1. Fine-tune and Filter in One Command
```bash
python crossencoder_finetune_and_filter.py
