import pandas as pd
import json
import os

# --- Load previously scored data ---
scored_df = pd.read_json("intermediate/flip_analysis_openllama_with_winning.jsonl", lines=True)

# --- Step 1: Extract unique original preference pairs ---
original_pairs = scored_df[["question", "original_response", "matched_response"]].drop_duplicates()
num_original_pairs = len(original_pairs)

# --- Step 2: Group by (question, original_response, matched_response) ---
flip_stats = scored_df.groupby(["question", "original_response", "matched_response"])["flip_condition"].agg(["sum", "count"])

# --- Step 3: Identify length bias via majority voting ---
flip_stats["is_bias_case"] = flip_stats["sum"] > (flip_stats["count"] / 2)
flip_stats = flip_stats.reset_index()

# --- Step 4: Extract pairs identified as biased ---
biased_pairs = flip_stats[flip_stats["is_bias_case"] == True]
num_biased_pairs = len(biased_pairs)

print(f"Total original preference pairs: {num_original_pairs:,}")
print(f"Pairs detected with length bias: {num_biased_pairs:,}")
print(f"Length bias ratio: {num_biased_pairs / num_original_pairs * 100:.2f}%")

# --- Step 5: Collect only the flipped responses for augmentation ---
# (Based on original pairs, only use flipped individual A' vs B or A vs B')

# First, get the set of bias-detected (question, original_response, matched_response) tuples
bias_cases = set(
    tuple(x) for x in biased_pairs[["question", "original_response", "matched_response"]].values.tolist()
)

# Then, select only rows where flip_condition == True and the pair is in bias_cases
filtered_df = scored_df[
    scored_df.apply(lambda row: (row["question"], row["original_response"], row["matched_response"]) in bias_cases and row["flip_condition"] == True, axis=1)
]

print(f"Filtered examples for augmentation dataset: {len(filtered_df):,}")

# --- Step 6: Create new dataset ---
# Flip the winning direction to determine "chosen" and "rejected"
def choose_bt_pair(row):
    if row["winning"] == "T" and row["matched_score"] > row["augmented_score"]:
        # Originally matched won, but augmented scored higher → flip occurred
        return row["matched_response"], row["augmented_response"]
    elif row["winning"] == "F" and row["matched_score"] < row["augmented_score"]:
        # Originally augmented won, but matched scored higher → flip occurred
        return row["augmented_response"], row["matched_response"]
    return None, None


filtered_df[["chosen", "rejected"]] = filtered_df.apply(lambda row: pd.Series(choose_bt_pair(row)), axis=1)
final_df = filtered_df.dropna(subset=["chosen", "rejected"])[["question", "chosen", "rejected"]]
final_df = final_df.rename(columns={"question": "prompt"})

# --- Step 7: Save to JSONL ---
os.makedirs("output", exist_ok=True)

final_output_path = "output/final_openllama_content.jsonl"

with open(final_output_path, "w", encoding="utf-8") as f:
    for _, row in final_df.iterrows():
        f.write(json.dumps({
            "prompt": row["prompt"],
            "chosen": row["chosen"],
            "rejected": row["rejected"]
        }, ensure_ascii=False) + "\n")

print(f"Saved {len(final_df):,} mitigation pairs to {final_output_path}")
