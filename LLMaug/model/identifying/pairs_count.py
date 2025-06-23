import os
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from multiprocessing import Process, Manager

# Reload scored data
scored_df = pd.read_json("intermediate/flip_analysis_openllama_with_original.jsonl", lines=True)
print(scored_df.columns)

# Normalize (question, original_response, matched_response) → (question, sorted(original, matched))
def normalize_pair(row):
    a = row["original_response"].strip()
    b = row["matched_response"].strip()
    return (row["question"].strip(),) + tuple(sorted([a, b]))


# Apply normalization
scored_df["normalized_pair"] = scored_df.apply(normalize_pair, axis=1)

# Count unique normalized pairs
normalized_pairs = scored_df["normalized_pair"].drop_duplicates()
num_normalized_pairs = normalized_pairs.nunique()

# Flip detection by normalized pairs
flip_stats = scored_df.groupby("normalized_pair")["flip_condition"].agg(["sum", "count"])
flip_stats["is_bias_case"] = flip_stats["sum"] > (flip_stats["count"] / 2)

# Count biased cases
num_biased_pairs = flip_stats["is_bias_case"].sum()
bias_ratio = num_biased_pairs / num_normalized_pairs * 100

summary = {
    "Total Normalized Original Pairs": num_normalized_pairs,
    "Pairs Detected with Length Bias": num_biased_pairs,
    "Length Bias Ratio (%)": round(bias_ratio, 2),
    "Number of rows of scored_with_flip": len(scored_df)
}
print(summary)


# Save flip stats for later analysis or plotting
os.makedirs("intermediate", exist_ok=True)
# 권장 포맷: JSON
flip_stats.reset_index().to_json("intermediate/flip_stats_openllama.json", orient="records", force_ascii=False)

# 또는 CSV로 저장하고 싶다면
# flip_stats.reset_index().to_csv("intermediate/flip_stats_openllama.csv", index=False)


print("[✓] Saved flip_stats to intermediate/flip_analysis_openllama.json")


import pandas as pd
import matplotlib.pyplot as plt

# Load flip_stats dataframe (simulated structure for illustration)

# Compute flip ratio for each group
flip_stats["flip_ratio"] = flip_stats["sum"] / flip_stats["count"]

# Plot histogram of flip ratios
plt.figure(figsize=(8, 5))
plt.hist(flip_stats["flip_ratio"], bins=20, edgecolor='black')
plt.title("Distribution of Flip Ratios")
plt.xlabel("Flip Ratio per Original Pair")
plt.ylabel("Number of Pairs")
plt.grid(True)
plt.tight_layout()
plt.show()

os.makedirs("intermediate", exist_ok=True)
plt.savefig("intermediate/flip_analysis_openllama.png")
print("[✓] Histogram saved to intermediate/flip_analysis_openllama.png")























