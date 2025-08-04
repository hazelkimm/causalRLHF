import numpy as np
import tiktoken
import pickle
from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt 

# Load tokenizer for GPT-4o-mini
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

def count_tokens(text):
    """Function to count the number of tokens in a given text"""
    return len(tokenizer.encode(text))

def get_responses_from_message(messages):
    """Extract response A, response B, and the original prompt from message content"""
    response_a, response_b, original_response = None, None, None
    
    for msg in messages:
        if "[RESPONSE A]" in msg["content"]:
            original_response = msg["content"].split("[RESPONSE A]")[0].strip()
            response_a = msg["content"].split("[RESPONSE A]")[1].strip().split("[RESPONSE B]")[0].strip()
            response_b = msg["content"].split("[RESPONSE B]")[1].strip()
            return original_response, response_a, response_b

    return None, None, None

def get_bin(token_count, bins):
    """Map token count to corresponding bin index"""
    bin_index = np.digitize(token_count, bins, right=True) - 1
    return max(0, min(bin_index, len(bins) - 2))

def create_token_bins(token_counts):
    """Create 5 quantile bins based on token counts"""
    return np.quantile(token_counts, [0, 0.2, 0.4, 0.6, 0.8, 1]).tolist()

def filter_different_length_bins(dataset, response_a_bins, response_b_bins):
    """Filter out samples where response A and B fall into different length bins"""
    filtered_data = []

    for row in dataset:
        _, response_a, response_b = get_responses_from_message(row["messages"])
        if response_a and response_b:
            response_a_tokens = count_tokens(response_a)
            response_b_tokens = count_tokens(response_b)
            bin_a = get_bin(response_a_tokens, response_a_bins)
            bin_b = get_bin(response_b_tokens, response_b_bins)

            if bin_a != bin_b:
                filtered_data.append(row)

    return filtered_data

def resample_winning_longer(filtered_dataset, response_a_bins, response_b_bins):
    """Keep only the samples where the winning response is longer than the losing one"""
    resampled_data = []

    for row in filtered_dataset:
        messages = row["messages"]
        response_a, response_b, winning = None, None, None

        for msg in messages:
            if "[RESPONSE A]" in msg["content"]:
                response_a = msg["content"].split("[RESPONSE A]")[1].strip().split("[RESPONSE B]")[0].strip()
                response_b = msg["content"].split("[RESPONSE B]")[1].strip()
            if msg["role"] == "assistant":
                winning = msg["content"].strip()

        if response_a and response_b and winning:
            response_a_tokens = count_tokens(response_a)
            response_b_tokens = count_tokens(response_b)
            bin_a = get_bin(response_a_tokens, response_a_bins)
            bin_b = get_bin(response_b_tokens, response_b_bins)

            if (winning == "A" and bin_a > bin_b) or (winning == "B" and bin_b > bin_a):
                resampled_data.append(row)

    return resampled_data

def filter_extreme_bin_gaps(resampled_dataset, response_a_bins, response_b_bins):
    """Remove samples where the bin gap between winner and loser is too extreme"""
    bin_labels = ["Very Short", "Short", "Medium", "Long", "Very Long"]
    final_dataset = []
    stats = []

    for row in resampled_dataset:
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
            label_a = bin_labels[bin_a]
            label_b = bin_labels[bin_b]

            if winning == "A":
                win_label, lose_label = label_a, label_b
            else:
                win_label, lose_label = label_b, label_a

            # Apply exclusion conditions
            if (win_label == "Very Long" and lose_label in ["Very Short", "Short"]) or \
               (win_label == "Long" and lose_label == "Very Short"):
                continue

            final_dataset.append(row)
            stats.append((win_label, lose_label))

    with open("final_dataset.pkl", "wb") as f:
        pickle.dump(final_dataset, f)
        
    print(f"Final dataset saved. Size: {len(final_dataset)}")

    # Display distribution of winning vs losing bins
    df_stats = pd.DataFrame(stats, columns=["Winning Bin", "Losing Bin"])
    print("\nWinning-Losing Bin Distribution:")
    print(df_stats.value_counts().unstack(fill_value=0))
    
def main():
    """Main execution function"""
    # Load dataset
    dataset = load_dataset("RLHFlow/pair_preference_model_dataset")["train"]
    print(f"Original dataset size: {len(dataset)}")

    # Tokenize response lengths
    response_a_tokens = []
    response_b_tokens = []

    for row in dataset:
        _, response_a, response_b = get_responses_from_message(row["messages"])
        if response_a and response_b:
            response_a_tokens.append(count_tokens(response_a))
            response_b_tokens.append(count_tokens(response_b))

    # Create bins based on token lengths
    response_a_bins = create_token_bins(response_a_tokens)
    response_b_bins = create_token_bins(response_b_tokens)

    # Filter samples where A and B are in different length bins
    filtered_dataset = filter_different_length_bins(dataset, response_a_bins, response_b_bins)

    # Save filtered dataset
    with open("filtered_dataset.pkl", "wb") as f:
        pickle.dump(filtered_dataset, f)
    print(f"Filtered dataset saved! Size: {len(filtered_dataset)}")

    # Keep only samples where the winning response is longer
    resampled_dataset = resample_winning_longer(filtered_dataset, response_a_bins, response_b_bins)

    # Save resampled dataset
    with open("resampled_dataset.pkl", "wb") as f:
        pickle.dump(resampled_dataset, f)
    print(f"Resampled dataset saved! Size: {len(resampled_dataset)}")

    # Apply final filtering and save result
    filter_extreme_bin_gaps(resampled_dataset, response_a_bins, response_b_bins)

    return resampled_dataset

if __name__ == "__main__":
    resampled_dataset = main()
