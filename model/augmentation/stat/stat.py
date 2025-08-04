import json
from collections import Counter
import tiktoken

# Load tokenizer
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

# Define length bins
length_bins = {
    "Very Short": (1, 41),
    "Short": (41, 98),
    "Medium": (98, 204),
    "Long": (204, 377),
    "Very Long": (377, 5220)
}

# Return the bin name based on token count
def get_bin(token_count):
    for bin_name, (min_len, max_len) in length_bins.items():
        if min_len <= token_count < max_len:
            return bin_name
    return "Out of Range"

# Path to input file
file_path = "original_sampled_50000.jsonl"

# Initialize counters for each bin
a_bin_counts = Counter()
b_bin_counts = Counter()

# Read and process each line in the dataset
with open(file_path, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        messages = item.get("messages", [])
        user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")

        if "[RESPONSE A]" in user_msg and "[RESPONSE B]" in user_msg:
            try:
                # Extract responses A and B
                response_a = user_msg.split("[RESPONSE A]")[1].split("[RESPONSE B]")[0].strip()
                response_b = user_msg.split("[RESPONSE B]")[1].strip()

                # Count tokens
                token_a = len(tokenizer.encode(response_a))
                token_b = len(tokenizer.encode(response_b))

                # Get bin labels
                a_bin = get_bin(token_a)
                b_bin = get_bin(token_b)

                # Increment counts
                a_bin_counts[a_bin] += 1
                b_bin_counts[b_bin] += 1
            except Exception as e:
                print(f"Parsing error: {e}")
                continue

# Display token distribution for Response A
print("Length Bin Distribution (RESPONSE A):")
for bin_name in length_bins:
    print(f"- {bin_name:10}: {a_bin_counts[bin_name]} samples")
if a_bin_counts["Out of Range"]:
    print(f"-Out of Range : {a_bin_counts['Out of Range']} samples")

# Display token distribution for Response B
print("\nLength Bin Distribution (RESPONSE B):")
for bin_name in length_bins:
    print(f"- {bin_name:10}: {b_bin_counts[bin_name]} samples")
if b_bin_counts["Out of Range"]:
    print(f"-Out of Range : {b_bin_counts['Out of Range']} samples")


# Bar plot visualization
import matplotlib.pyplot as plt
import os

# Path to save the figure
save_path = "length_bin_distribution.png"

# Maintain consistent bin order
bin_order = list(length_bins.keys())

# Convert Counter to lists for plotting
a_counts = [a_bin_counts[bin_name] for bin_name in bin_order]
b_counts = [b_bin_counts[bin_name] for bin_name in bin_order]

# Bar settings
bar_width = 0.35
x = range(len(bin_order))

# Draw bar chart
plt.figure(figsize=(10, 6))
plt.bar(x, a_counts, width=bar_width, label='Response A', align='center')
plt.bar([i + bar_width for i in x], b_counts, width=bar_width, label='Response B', align='center')

# Add labels and title
plt.xticks([i + bar_width / 2 for i in x], bin_order)
plt.xlabel("Length Bin")
plt.ylabel("Number of Responses")
plt.title("Length Bin Distribution for Response A and B")
plt.legend()
plt.tight_layout()
plt.grid(axis='y', linestyle='--', alpha=0.5)

# Save plot
plt.savefig(save_path, dpi=300)
print(f"Plot saved: {save_path}")

# Show plot
plt.show()
