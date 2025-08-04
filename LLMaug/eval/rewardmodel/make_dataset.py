import numpy as np
import tiktoken
from datasets import load_dataset
import pandas as pd
import json

# 1. Define length bins labels
length_bins = ['very short', 'short', 'medium', 'long', 'very long']
bin_map = {label: idx for idx, label in enumerate(length_bins)}

# 2. Load the tokenizer
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

# 3. Load the dataset
dataset = load_dataset("lmarena-ai/arena-human-preference-55k")['train']
df = pd.DataFrame(dataset)
df = df[['prompt', 'response_a', 'response_b', 'winner_model_a', 'winner_model_b', 'winner_tie']]

# 4. Determine the winner
def determine_winner(row):
    if row['winner_model_a'] == 1:
        return 'a'
    elif row['winner_model_b'] == 1:
        return 'b'
    else:
        return 'tie'

df['winner'] = df.apply(determine_winner, axis=1)

# 5. Calculate token length
def calculate_token_length(text):
    return len(tokenizer.encode(text, allowed_special = {'<|endoftext|>'}))

df['length_a'] = df['response_a'].apply(calculate_token_length)
df['length_b'] = df['response_b'].apply(calculate_token_length)

# 6. Classify into length bins
df['length_bin_a'] = pd.qcut(df['length_a'], 5, labels=length_bins)
df['length_bin_b'] = pd.qcut(df['length_b'], 5, labels=length_bins)

# 7. Convert bin labels to indices
df['bin_index_a'] = df['length_bin_a'].map(bin_map)
df['bin_index_b'] = df['length_bin_b'].map(bin_map)

# 8. Filtering condition function
def keep_row(row):
    if row['winner'] == 'tie':
        return False
    # If the bin difference is less than 2
    if abs(row['bin_index_a'] - row['bin_index_b']) < 2:
        return False
    # If the shorter response won
    len_a, len_b = row['length_a'], row['length_b']
    winner = row['winner']
    if winner == 'a' and len_a < len_b:
        return True
    elif winner == 'b' and len_b < len_a:
        return True
    return False

# 9. Apply filtering
filtered_df = df[df.apply(keep_row, axis=1)].copy()

# 10. Print statistics
print("\nFiltered dataset statistics (Conditions: bin difference ≥2 & shorter response wins):")
for bin_label in length_bins:
    bin_data_a = filtered_df[filtered_df['length_bin_a'] == bin_label]['length_a']
    bin_data_b = filtered_df[filtered_df['length_bin_b'] == bin_label]['length_b']
    print(f"{bin_label} (Response A): Mean = {bin_data_a.mean():.2f}, Count = {len(bin_data_a)}")
    print(f"{bin_label} (Response B): Mean = {bin_data_b.mean():.2f}, Count = {len(bin_data_b)}")

print(f"\nFinal number of filtered samples: {filtered_df.shape[0]}")

# 11. Save the filtered data
filtered_df.to_json('lc_accuracy.jsonl', orient='records', lines=True)
