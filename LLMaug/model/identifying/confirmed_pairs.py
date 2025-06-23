import pandas as pd
import json
import os

# --- Load flip-detected data ---
scored_df = pd.read_json("intermediate/flip_analysis_openllama_with_original.jsonl", lines=True)
print(scored_df.columns)
# --- Normalize (question, original, matched) pair ---
def normalize_pair(row):
    a = row["original_response"].strip()
    b = row["matched_response"].strip()
    return (row["question"].strip(),) + tuple(sorted([a, b]))

scored_df["normalized_pair"] = scored_df.apply(normalize_pair, axis=1)

# --- Majority voting by normalized pair ---
flip_stats = scored_df.groupby("normalized_pair")["flip_condition"].agg(["sum", "count"])
flip_stats["is_bias_case"] = flip_stats["sum"] > (flip_stats["count"] / 2)
flip_stats = flip_stats[flip_stats["is_bias_case"]].reset_index()

# --- Reconstruct original (question, a, b) structure ---
bias_pairs = []
for _, row in flip_stats.iterrows():
    q, a, b = row["normalized_pair"]
    bias_pairs.append({
        "prompt": q,
        "original_response": a,
        "matched_response": b
    })

# --- Save ---
os.makedirs("intermediate", exist_ok=True)
bias_output_path = "intermediate/confirmed_flip_analysis_openllama_with_original.jsonl"

with open(bias_output_path, "w", encoding="utf-8") as f_out:
    for item in bias_pairs:
        f_out.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"[✓] Saved {len(bias_pairs):,} confirmed bias pairs to {bias_output_path}")


# with open(bias_output_path, "r", encoding="utf-8") as f:
#     line_count = sum(1 for _ in f)

# print(f"📊 총 행 개수: {line_count}")
