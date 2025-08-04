import numpy as np
import tiktoken
import pickle
from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt
import json

# Load GPT-4o-mini tokenizer
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

def count_tokens(text):
    """Count the number of tokens in a given text"""
    return len(tokenizer.encode(text))

def get_responses_from_message(messages):
    """Extract response A, response B, and original prompt from messages"""
    response_a, response_b, original_response = None, None, None

    for msg in messages:
        if "[RESPONSE A]" in msg["content"]:
            original_response = msg["content"].split("[RESPONSE A]")[0].strip()
            response_a = msg["content"].split("[RESPONSE A]")[1].strip().split("[RESPONSE B]")[0].strip()
            response_b = msg["content"].split("[RESPONSE B]")[1].strip()
            return original_response, response_a, response_b

    return None, None, None

def get_bin(token_count, bins):
    """Map a token count to the appropriate bin index"""
    bin_index = np.digitize(token_count, bins, right=True) - 1
    return max(0, min(bin_index, len(bins) - 2))

def create_token_bins(token_counts):
    """Create 5 quantile-based token length bins"""
    return np.quantile(token_counts, [0, 0.2, 0.4, 0.6, 0.8, 1]).tolist()

def resample_winning_shorter(dataset, response_a_bins, response_b_bins):
    """
    Filter samples where the winning response is shorter than the losing one,
    and the bin difference is 2 or more
    """
    bin_labels = ["Very Short", "Short", "Medium", "Long", "Very Long"]
    selected_data = []
    stats = []

    for row in dataset:
        messages = row["messages"]
        response_a, response_b, winning = None, None, None

        for msg in messages:
            if "[RESPONSE A]" in msg["content"]:
                response_a = msg["content"].split("[RESPONSE A]")[1].strip().split("[RESPONSE B]")[0].strip()
                response_b = msg["content"].split("[RESPONSE B]")[1].strip()
            if msg["role"] == "assistant":
                winning = msg["content"].strip()

        if response_a and response_b and winning:
            tokens_a = count_tokens(response_a)
            tokens_b = count_tokens(response_b)
            bin_a = get_bin(tokens_a, response_a_bins)
            bin_b = get_bin(tokens_b, response_b_bins)

            if winning == "A" and tokens_a < tokens_b and abs(bin_a - bin_b) >= 2:
                selected_data.append(row)
                stats.append((bin_labels[bin_a], bin_labels[bin_b]))
            elif winning == "B" and tokens_b < tokens_a and abs(bin_b - bin_a) >= 2:
                selected_data.append(row)
                stats.append((bin_labels[bin_b], bin_labels[bin_a]))

    # Save and print bin distribution stats
    with open("final_eval_dataset.pkl", "wb") as f:
        pickle.dump(selected_data, f)

    print(f"\nFiltered dataset where shorter response wins with large bin gap: {len(selected_data)}")
    df_stats = pd.DataFrame(stats, columns=["Winning Bin", "Losing Bin"])
    print("\nWinning (Shorter) vs Losing Bin Distribution (Gap ≥ 2):")
    print(df_stats.value_counts().unstack(fill_value=0))

    return selected_data

def save_as_jsonl(data, filename):
    """Save dataset as JSONL file"""
    with open(filename, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(data)} rows to {filename}")

def preview_jsonl(filename, num_lines=2):
    """Preview first few lines of a JSONL file"""
    print(f"\n--- Previewing first {num_lines} lines of {filename} ---")
    with open(filename, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= num_lines:
                break
            print(json.loads(line))  # Print as Python dict

def main():
    """Main execution function"""
    # Load dataset
    dataset = load_dataset("RLHFlow/pair_preference_model_dataset")["train"]
    print(f"Original dataset size: {len(dataset)}")

    # Compute token lengths for responses
    response_a_tokens = []
    response_b_tokens = []

    for row in dataset:
        _, response_a, response_b = get_responses_from_message(row["messages"])
        if response_a and response_b:
            res
