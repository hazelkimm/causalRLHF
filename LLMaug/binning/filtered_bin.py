import numpy as np
import pandas as pd
import tiktoken
from datasets import load_dataset
import matplotlib.pyplot as plt

# Load GPT-4o tokenizer
tokenizer = tiktoken.get_encoding("cl100k_base")

# Load dataset
# dataset = load_dataset("RLHFlow/pair_preference_model_dataset")
# sampled_data = dataset["train"]
sampled_data = pd.read_pickle("resampled_dataset.pkl")

print(f"Dataset size: {len(sampled_data)}")  # Check dataset size

# Lists to store token counts of Response A and B
response_a_tokens = []
response_b_tokens = []

for row in sampled_data:
    messages = row["messages"]
    
    response_a = None
    response_b = None
    
    for msg in messages:
        if "[RESPONSE A]" in msg["content"]:
            response_a = msg["content"].split("[RESPONSE A]")[1].strip()
            response_a = response_a.split("[RESPONSE B]")[0].strip()
            response_b = msg["content"].split("[RESPONSE B]")[1].strip()
    
    if response_a and response_b:
        response_a_tokens.append(len(tokenizer.encode(response_a)))
        response_b_tokens.append(len(tokenizer.encode(response_b)))

# 🔹 Function to compute statistics (handles empty list cases)
def compute_stats(token_counts):
    if not token_counts:  # If the list is empty
        return {"min": None, "max": None, "std": None, "avg": None}
    
    return {
        "min": np.min(token_counts),
        "max": np.max(token_counts),
        "std": np.std(token_counts),
        "avg": np.mean(token_counts)
    }

# Compute statistics for Response A and B
response_a_stats = compute_stats(response_a_tokens)
response_b_stats = compute_stats(response_b_tokens)

# Convert statistics to DataFrame
df_stats = pd.DataFrame({
    "Metric": ["Min", "Max", "Standard Deviation", "Average"],
    "Response A": [response_a_stats["min"], response_a_stats["max"], response_a_stats["std"], response_a_stats["avg"]],
    "Response B": [response_b_stats["min"], response_b_stats["max"], response_b_stats["std"], response_b_stats["avg"]]
})

df_stats
print(df_stats)

# Calculate quantile ranges to divide into 5 bins
response_a_bins = np.quantile(response_a_tokens, [0, 0.2, 0.4, 0.6, 0.8, 1])
response_b_bins = np.quantile(response_b_tokens, [0, 0.2, 0.4, 0.6, 0.8, 1])

# Define bin labels
bin_labels = ["Very Short", "Short", "Medium", "Long", "Very Long"]

# Categorize token lengths into defined bins
response_a_categories = pd.cut(response_a_tokens, bins=response_a_bins, labels=bin_labels, include_lowest=True)
response_b_categories = pd.cut(response_b_tokens, bins=response_b_bins, labels=bin_labels, include_lowest=True)

# Count samples in each category
response_a_counts = pd.Series(response_a_categories).value_counts().sort_index()
response_b_counts = pd.Series(response_b_categories).value_counts().sort_index()

# Create DataFrame for bin counts
df_token_bins = pd.DataFrame({
    "Category": bin_labels,
    "Response A Count": response_a_counts.values,
    "Response B Count": response_b_counts.values
})

print(df_token_bins)

# Define bin labels again (for clarity in the next output)
bin_labels = ["Very Short", "Short", "Medium", "Long", "Very Long"]

# Create DataFrame to display bin ranges
df_bin_ranges = pd.DataFrame({
    "Category": bin_labels,
    "Response A Bin Range": list(zip(response_a_bins[:-1], response_a_bins[1:])),
    "Response B Bin Range": list(zip(response_b_bins[:-1], response_b_bins[1:]))
})

print(df_bin_ranges)

# Count how many responses exceed 512 tokens
response_a_above_512 = sum(1 for x in response_a_tokens if x > 512)
response_b_above_512 = sum(1 for x in response_b_tokens if x > 512)

# Print counts of responses over 512 tokens
print("response a above 512 tokens:", response_a_above_512)
print("response b above 512 tokens:", response_b_above_512)

# Plot histograms
plt.figure(figsize=(12, 5))
plt.hist(response_a_tokens, bins=50, alpha=0.6, label="Response A", edgecolor="black")
plt.hist(response_b_tokens, bins=50, alpha=0.6, label="Response B", edgecolor="black")

# Set graph properties
plt.xlabel("Token Count")
plt.ylabel("Frequency")
plt.title("Token Count Distribution for Response A and B")
plt.legend()
# plt.yscale("log/")  # Uncomment if many long documents are skewing the view

# Show and save the graph
plt.show(block=True)
plt.savefig("token_distribution.png", dpi=300)

