import pandas as pd
import json
import glob
import os
from tqdm import tqdm

SAVE_DIR = "data"
all_files = glob.glob(os.path.join(SAVE_DIR, "augmented_data_all_length_fixed*.csv"))
jsonl_path = os.path.join(SAVE_DIR, "augmented_data_all_full_length_fixed.jsonl")

with open(jsonl_path, 'w', encoding='utf-8') as jsonl_file:
    for csv_file in tqdm(all_files, desc="Converting to JSONL"):
        try:
            for chunk in pd.read_csv(csv_file, chunksize=1000):  # chunksize는 메모리 사용 최소화용
                for _, row in chunk.iterrows():
                    json_str = json.dumps(row.to_dict(), ensure_ascii=False)
                    jsonl_file.write(json_str + "\n")
        except Exception as e:
            print(f"[ERROR] Failed reading {csv_file}: {e}")



target_bin_files = glob.glob(os.path.join(SAVE_DIR, "augmented_data_target_bin_length_fixed*.csv"))
target_bin_files.sort()  # 선택적으로 정렬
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
            


all_files2 = glob.glob(os.path.join(SAVE_DIR, "augmented_data_all_content_fixed*.jsonl"))
# jsonl 읽기 (lines=True 옵션!)
df_all2 = pd.concat([pd.read_json(f, lines=True) for f in all_files2], ignore_index=True)
# jsonl로 저장 (lines=True 옵션!)
df_all2.to_json(os.path.join(SAVE_DIR, "augmented_data_all_full_content_fixed.jsonl"), orient="records", lines=True, force_ascii=False)
print(f"[✓] Saved merged all content-fixed jsonl to {SAVE_DIR}/augmented_data_all_full_content_fixed.jsonl")

# ---------------------
# target bin content fixed 합치기
# ---------------------
target_bin_files2 = glob.glob(os.path.join(SAVE_DIR, "augmented_data_target_bin_content_fixed*.jsonl"))
df_target2 = pd.concat([pd.read_json(f, lines=True) for f in target_bin_files2], ignore_index=True)
df_target2.to_json(os.path.join(SAVE_DIR, "augmented_data_target_bin_full_content_fixed.jsonl"), orient="records", lines=True, force_ascii=False)
print(f"[✓] Saved merged target-bin content-fixed jsonl to {SAVE_DIR}/augmented_data_target_bin_full_content_fixed.jsonl")