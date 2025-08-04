import pandas as pd
import json
import glob
import os
from tqdm import tqdm

SAVE_DIR = "data"

# === 1. Merge all length-fixed CSVs into one JSONL file ===
all_files = glob.glob(os.path.join(SAVE_DIR, "augmented_data_all_length_fixed*.csv"))
jsonl_path = os.path.join(SAVE_DIR, "augmented_data_all_full_length_fixed.jsonl")

with open(jsonl_path, 'w', encoding='utf-8') as jsonl_file:
    for csv_file in tqdm(all_files, desc="Converting to JSONL"):
        try:
            for chunk in pd.read_csv(csv_file, chunksize=1000):  # Read in chunks to reduce memory usage
                for _, row in chunk.iterrows():
                    json_str = json.dumps(row.to_dict(), ensure_ascii=False)
                    jsonl_file.write(json_str + "\n")
        except Exception as e:
            print(f"[ERROR] Failed reading {csv_file}: {e}")

# === 2. Merge length-fixed CSVs with target bin into a single JSONL ===
target_bin_files = glob.glob(os.path.join(SAVE_DIR, "augmented_data_target_bin_length_fixed*.csv"))
target_bin_files.sort()  # Optional: sort for consistency
jsonl_target_path = os.path.join(SAVE_DIR, "augmented_data_target_bin_length_fixed.jsonl")

with open(jsonl_target_path, 'w', encoding='utf-8') as jsonl_file:
    for csv_file in tqdm(target_bin_files, desc="Converting Target Bin CSVs to JSONL"):
        try:
            for chunk in pd.read_csv(csv_file, chunksize=1000):
                for _, row in chunk.iterrows():
                    json_str = json.dumps(row.to_dict(), ensure_ascii=False)
                    jsonl_file.write(json_str + "\n")
        except Exception as e:
            print(f"[ERROR] Failed reading {csv_file}: {e}")

# === 3. Merge all content-fixed JSONL files into one ===
all_files2 = glob.glob(os.path.join(SAVE_DIR, "augmented_data_all_content_fixed*.jsonl"))
df_all2 = pd.concat([pd.read_json(f, lines=True) for f in all_files2], ignore_index=True)
df_all2.to_json(os.path.join(SAVE_DIR, "augmented_data_all_full_content_fixed.jsonl"),
                orient="records", lines=True, force_ascii=False)
print(f"Saved merged all content-fixed jsonl to {SAVE_DIR}/augmented_data_all_full_content_fixed.jsonl")

# === 4. Merge content-fixed JSONL files (with target bins) into one ===
target_bin_files2 = glob.glob(os.path.join(SAVE_DIR, "augmented_data_target_bin_content_fixed*.jsonl"))
df_target2 = pd.concat([pd.read_json(f, lines=True) for f in target_bin_files2], ignore_index=True)
df_target2.to_json(os.path.join(SAVE_DIR, "augmented_data_target_bin_full_content_fixed.jsonl"),
                   orient="records", lines=True, force_ascii=False)
print(f"Saved merged target-bin content-fixed jsonl to {SAVE_DIR}/augmented_data_target_bin_full_content_fixed.jsonl")
