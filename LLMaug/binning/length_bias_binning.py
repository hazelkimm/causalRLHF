import pickle
from collections import Counter, defaultdict
from length_binning import (
    count_tokens,
    get_bin,
    response_a_bins,
    response_b_bins,
    bin_labels
)

def get_responses_from_message(messages):
    """messages에서 response A, response B 추출"""
    for msg in messages:
        if "[RESPONSE A]" in msg["content"]:
            response_a = msg["content"].split("[RESPONSE A]")[1].strip().split("[RESPONSE B]")[0].strip()
            response_b = msg["content"].split("[RESPONSE B]")[1].strip()
            return response_a, response_b
    return None, None

def analyze_resampled_dataset(path="resampled_dataset.pkl"):
    with open(path, "rb") as f:
        dataset = pickle.load(f)

    bin_counts_a = Counter()
    bin_counts_b = Counter()

    token_stats_a = defaultdict(list)
    token_stats_b = defaultdict(list)

    print("📏 Token Bin Ranges (Predefined):")
    for i in range(len(bin_labels)):
        min_a = int(response_a_bins[i])
        max_a = int(response_a_bins[i + 1])
        min_b = int(response_b_bins[i])
        max_b = int(response_b_bins[i + 1])
        print(f"\nBin {i} - {bin_labels[i]}")
        print(f"  - Response A: {min_a} ~ {max_a} tokens")
        print(f"  - Response B: {min_b} ~ {max_b} tokens")

    print("\nCalculating bin distribution and actual min/max tokens...\n")

    for row in dataset:
        response_a, response_b = get_responses_from_message(row["messages"])
        if response_a and response_b:
            token_a = count_tokens(response_a)
            token_b = count_tokens(response_b)

            bin_a = get_bin(token_a, response_a_bins)
            bin_b = get_bin(token_b, response_b_bins)

            bin_counts_a[bin_a] += 1
            bin_counts_b[bin_b] += 1

            token_stats_a[bin_a].append(token_a)
            token_stats_b[bin_b].append(token_b)

    print("Response A Length Bin Distribution + Token Ranges:")
    for i in range(len(bin_labels)):
        tokens = token_stats_a[i]
        if tokens:
            print(f"  - {bin_labels[i]} (Bin {i}): {bin_counts_a[i]}개 | min={min(tokens)} / max={max(tokens)}")
        else:
            print(f"  - {bin_labels[i]} (Bin {i}): 0개")

    print("\nResponse B Length Bin Distribution + Token Ranges:")
    for i in range(len(bin_labels)):
        tokens = token_stats_b[i]
        if tokens:
            print(f"  - {bin_labels[i]} (Bin {i}): {bin_counts_b[i]}개 | min={min(tokens)} / max={max(tokens)}")
        else:
            print(f"  - {bin_labels[i]} (Bin {i}): 0개")

if __name__ == "__main__":
    analyze_resampled_dataset()
