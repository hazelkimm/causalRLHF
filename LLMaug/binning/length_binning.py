import numpy as np
import tiktoken
from datasets import load_dataset
import pickle

# Load the tokenizer for GPT-4o-mini
# tokenizer = tiktoken.get_encoding("cl100k_base")
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

def count_tokens(text):
    return len(tokenizer.encode(text))

# Lists to store token counts of Response A and B
response_a_tokens = []
response_b_tokens = []

response_a_bins = None
response_b_bins = None

# Define bin labels
bin_labels = ["Very Short", "Short", "Medium", "Long", "Very Long"]

def load_and_process_data():
    """Load the dataset and compute token counts and bins"""
    global response_a_tokens, response_b_tokens, response_a_bins, response_b_bins  # ✅ Update global variables

    if not response_a_tokens:  # Skip if already processed
        # with open("resampled_dataset.pkl", "rb") as f:
        #     dataset = pickle.load(f)
        dataset = load_dataset("RLHFlow/pair_preference_model_dataset")["train"]

        for row in dataset:
            messages = row["messages"]
            
            response_a = None
            response_b = None
            
            for msg in messages:
                if "[RESPONSE A]" in msg["content"]:
                    response_a = msg["content"].split("[RESPONSE A]")[1].strip()
                    response_a = response_a.split("[RESPONSE B]")[0].strip()
                    response_b = msg["content"].split("[RESPONSE B]")[1].strip()
            
            if response_a and response_b:
                response_a_tokens.append(count_tokens(response_a))
                response_b_tokens.append(count_tokens(response_b))

        # ✅ Compute quantile bins for token lengths
        if len(response_a_tokens) > 0:
            response_a_bins = np.quantile(response_a_tokens, [0, 0.2, 0.4, 0.6, 0.8, 1]).tolist()
        else:
            response_a_bins = [1, 50, 100, 200, 400, 800]  # Default fallback bins

        if len(response_b_tokens) > 0:
            response_b_bins = np.quantile(response_b_tokens, [0, 0.2, 0.4, 0.6, 0.8, 1]).tolist()
        else:
            response_b_bins = [1, 50, 100, 200, 400, 800]  # Default fallback bins

    return dataset

def get_bin_label(token_count, bins, labels):
    """Get the bin label corresponding to a token count"""
    bin_index = np.digitize(token_count, bins) - 1
    return labels[min(bin_index, len(labels) - 1)]

# Find which bin a token count belongs to
def get_bin(token_count, bins):
    """
    Determine the bin index for a given token count.
    """
    if isinstance(bins, np.ndarray):  # Convert to list if input is a numpy array
        bins = bins.tolist()

    # Find the bin index using right-aligned digitizing
    bin_index = np.digitize(token_count, bins, right=True) - 1

    # ✅ Ensure index stays within valid range
    bin_index = max(0, min(bin_index, len(bins) - 2))

    return bin_index

# Deprecated version: range of the whole bin list
# def get_target_bin_length(target_bins):
#     """
#     Return the full range (min, max) of a given bin list.
#     """
#     ...

def get_target_bin_length(original_tokens, bins):
    """
    Return the (min, max) range of the bin that a token count falls into.

    Parameters:
    - original_tokens: token count to evaluate
    - bins: list of bin boundaries

    Returns:
    - (min_length, max_length) of the corresponding bin
    """
    if isinstance(bins, np.ndarray):
        bins = bins.tolist()

    # Find the bin index for the token count
    original_bin_index = get_bin(original_tokens, bins)

    if original_bin_index is None or original_bin_index < 0 or original_bin_index >= len(bins) - 1:
        print(f"Warning: No valid bin found for {original_tokens}. Available bins: {bins}")
        return None

    # Return the min and max of the matched bin
    min_length = bins[original_bin_index]
    max_length = bins[original_bin_index + 1]

    return min_length, max_length

def is_in_same_bin(original_tokens, augmented_tokens, bins):
    """Check whether two token counts fall into the same bin"""
    return get_bin(original_tokens, bins) == get_bin(augmented_tokens, bins)

# Check how many responses are longer than a given token threshold (e.g., 700)
def count_long_responses(threshold=700):
    a_over_threshold = [t for t in response_a_tokens if t > threshold]
    b_over_threshold = [t for t in response_b_tokens if t > threshold]

    print(f"[Response A] Token count > {threshold}: {len(a_over_threshold)} samples")
    print(f"[Response B] Token count > {threshold}: {len(b_over_threshold)} samples")

    # Plot histogram for visual inspection
    import matplotlib.pyplot as plt

    if a_over_threshold:
        plt.figure()
        plt.hist(a_over_threshold, bins=20)
        plt.title(f"Response A - Token Count > {threshold}")
        plt.xlabel("Token Count")
        plt.ylabel("Frequency")
        plt.show()

    if b_over_threshold:
        plt.figure()
        plt.hist(b_over_threshold, bins=20)
        plt.title(f"Response B - Token Count > {threshold}")
        plt.xlabel("Token Count")
        plt.ylabel("Frequency")
        plt.show()

# Load dataset and initialize bins
dataset = load_and_process_data()
print("Length Binning Done!")

# count_long_responses(700)  # Optional analysis

# Explicitly expose these in module scope
__all__ = [
    "dataset", 
    "response_a_bins", 
    "response_b_bins", 
    "bin_labels", 
    "count_tokens", 
    "get_bin", 
    "get_bin_label", 
    "get_target_bin", 
    "is_in_same_bin"
]
