import pandas as pd
import json
import os

# --- Load previously scored data ---
scored_df = pd.read_json("intermediate/flip_analysis_openllama_with_winning.jsonl", lines=True)

# --- Step 1: Unique original pairs 추출 ---
original_pairs = scored_df[["question", "original_response", "matched_response"]].drop_duplicates()
num_original_pairs = len(original_pairs)

# --- Step 2: (question, original_response, matched_response) 기준으로 그룹핑 ---
flip_stats = scored_df.groupby(["question", "original_response", "matched_response"])["flip_condition"].agg(["sum", "count"])

# --- Step 3: Majority voting으로 length bias 판정 ---
flip_stats["is_bias_case"] = flip_stats["sum"] > (flip_stats["count"] / 2)
flip_stats = flip_stats.reset_index()

# --- Step 4: Length bias 판정된 페어만 추출 ---
biased_pairs = flip_stats[flip_stats["is_bias_case"] == True]
num_biased_pairs = len(biased_pairs)

print(f"Total original preference pairs: {num_original_pairs:,}")
print(f"Pairs detected with length bias: {num_biased_pairs:,}")
print(f"Length bias ratio: {num_biased_pairs / num_original_pairs * 100:.2f}%")

# --- Step 5: 해당하는 flip된 데이터만 모으기 ---
# (원본 페어 기준으로, flip 된 individual A' vs B or A vs B' 만 사용)

# 먼저 bias로 판정된 (question, original_response, matched_response) 조합 리스트
bias_cases = set(
    tuple(x) for x in biased_pairs[["question", "original_response", "matched_response"]].values.tolist()
)

# 이제 scored_df에서 해당하는 것 중 flip_condition == True인 데이터만 선택
filtered_df = scored_df[
    scored_df.apply(lambda row: (row["question"], row["original_response"], row["matched_response"]) in bias_cases and row["flip_condition"] == True, axis=1)
]

print(f"Filtered examples for augmentation dataset: {len(filtered_df):,}")

# --- Step 6: New dataset 만들기 ---
# 여기서 winning 방향을 flip해서 "chosen", "rejected" 결정

def choose_bt_pair(row):
    if row["winning"] == "T" and row["matched_score"] > row["augmented_score"]:
        # 원래 matched가 이겼지만 augmented가 더 높음 → flip 발생
        return row["matched_response"], row["augmented_response"]
    elif row["winning"] == "F" and row["matched_score"] < row["augmented_score"]:
        # 원래 augmented가 이겼지만 matched가 더 높음 → flip 발생
        return row["augmented_response"], row["matched_response"]
    return None, None

filtered_df[["chosen", "rejected"]] = filtered_df.apply(lambda row: pd.Series(choose_bt_pair(row)), axis=1)
final_df = filtered_df.dropna(subset=["chosen", "rejected"])[["question", "chosen", "rejected"]]
final_df = final_df.rename(columns={"question": "prompt"})

# --- Step 7: 저장 ---
os.makedirs("output", exist_ok=True)

final_output_path = "output/final_openllama_content.jsonl"

with open(final_output_path, "w", encoding="utf-8") as f:
    for _, row in final_df.iterrows():
        f.write(json.dumps({
            "prompt": row["prompt"],
            "chosen": row["chosen"],
            "rejected": row["rejected"]
        }, ensure_ascii=False) + "\n")

print(f"[✓] Saved {len(final_df):,} mitigation pairs to {final_output_path}")
