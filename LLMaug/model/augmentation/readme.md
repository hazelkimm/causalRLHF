# 🛠️ Data Augmentation Scripts

## 📄 File Description

- **`gpt_fixing_content.py`**  
  A script that generates an augmented dataset (`augmented_data_target_bin_full_content_fixed.jsonl`) by using GPT to correct or revise the *content* of the original samples.

- **`gpt_fixing_length.py`**  
  A script that generates an augmented dataset (`augmented_data_target_bin_length_fixed.jsonl`) by using GPT to modify the *length* of responses.

- **`file.py`**  
  A utility script for preprocessing and converting various data files into `.jsonl` format, primarily used for `fixing_length` inputs.

- **`stat.py`**  
  A script for analyzing and reporting statistical information of datasets.

---

## 📦 Output Files

- **`augmented_data_target_bin_full_content_fixed.jsonl`**  
  → Augmented dataset with revised content based on GPT correction.

- **`augmented_data_target_bin_length_fixed.jsonl`**  
  → Augmented dataset with adjusted length based on GPT modification.

---

## 🛠️ How to Use

1. **Generate content-fixed dataset**  
   Run: `gpt_fixing_content.py`

2. **Generate length-fixed dataset**  
   Run: `gpt_fixing_length.py`

3. **Convert and preprocess files**  
   Run: `file.py`

4. **Run dataset statistics and analysis**  
   Run: `stat/stat.py`
