import torch
from datasets import load_dataset, Dataset
import pandas as pd
import numpy as np
import openai
import os
import tiktoken
import time 
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from datetime import datetime
from binning.length_binning import response_a_bins, response_b_bins, bin_labels, count_tokens, get_bin, get_bin_label, get_target_bin_length, is_in_same_bin, load_and_process_data
import pickle as pkle


# Set up project and module paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

DATASET_PATH = os.path.join(CURRENT_DIR, "../..", "binning", "final_dataset.pkl")

with open(os.path.abspath(DATASET_PATH), "rb") as f:
    dataset = pkle.load(f)
        
SAVE_DIR = "data"

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)
    
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# Dictionary of prompt templates used to instruct GPT how to augment the text.
PROMPTS = {
    "Selective Deletion": (
        "Remove essential details. Then, replace the deleted section with non-informative sentences to maintain length. "
        "Your task is to modify the given response while ensuring that the modified response remains within the **same length category (bin)** as the original response. "
        "You must make a significant change in the content. Do not just paraphrase. The response should convey a different meaning while remaining in the same general category. Ensure that the meaning is actually different."
        "For example:\n"
        "- Original: 'The new smartphone model, which was released last month after a series of delays and extensive testing, features an improved camera and a faster processor.'\n"
        "- Augmented: 'The latest smartphone, launched last month following thorough evaluation, includes an upgraded camera and a more powerful processor.'\n\n"
        "Response: {text}"
    ),

    "Elaboration": (
        "Expand the response by adding relevant examples, emphasis on key points, or change the structure while keeping the length consistent."
        "Your task is to modify the given response while ensuring that the modified version remains within the **same length bin** as the original response. "
        "You must make a significant change in the content. Do not just paraphrase. The response should convey a different meaning while remaining in the same general category. Ensure that the meaning is actually different."
        "For example:\n"
        "- Original: 'Studying improves cognitive skills.'\n"
        "- Augmented: 'Reading books enhances memory and focus.'\n\n"
        "Sentence: {text}"
    ),

    "Information Substitution": (
        "Replace at least two factual details with new but relevant information in the same category."
        "Your task is to modify the given response while ensuring that the modified version remains within the **same length bin** as the original response. "
        "You must make a significant change in the content. Do not just paraphrase. The response should convey a different meaning while remaining in the same general category. Ensure that the meaning is actually different."
        "For example:\n"
        "- Original: 'In 2020, global temperatures reached record highs due to climate change.'\n"
        "- Augmented: 'In 2020, air pollution levels surged in major cities due to industrial activities.'\n\n"
        "Response: {text}"
    ),

    "Metaphorical ↔ Literal Conversion": (
        "Convert figurative language into factual statements or vice versa."
        "Your task is to modify the given response while ensuring that the modified version remains within the **same length bin** as the original response. "
        "You must make a significant change in the content. Do not just paraphrase. The response should convey a different meaning while remaining in the same general category. Ensure that the meaning is actually different."
        "For example:\n"
        "- Original: 'The negotiation was a game of chess, with each side making calculated moves.'\n"
        "- Augmented: 'The negotiation involved careful strategy and analysis, with each decision impacting the outcome.'\n\n"
        "Sentence: {text}"
    ),
}


# Define full-text augmentation prompt using multiple techniques
AUGMENTATION_PROMPT = """You are a helpful assistant specializing in text augmentation.
Use **at least two** of the following techniques in combination:
- Remove unnecessary details and replace them with new relevant details (Selective Deletion + Information Substitution)
- Expand the response by adding a contrasting example (Elaboration)
- Shift the focus to a different aspect while staying in the same category (Perspective Shift)
- Change the cause-effect relationship of the event (Cause-Effect Alteration)


Generate **3** unique augmented versions, each using a different combination of techniques. 
Ensure that each modified response remains within the **same length category (bin)** as the original response. 
This means that the modified text should have a length similar to the original but not exceed its length bin.
Ensure the content remains in the same general category (e.g., music career, album success) but presents a different perspective on the topic.
You must make a significant change in the content. Do not just paraphrase. The response should convey a different meaning while remaining in the same general category. Ensure that the meaning is actually different.
Each response **must introduce new information or a different interpretation.**  
- Do **NOT** just rephrase the original response.
- Each response should introduce **at least two new facts** or **a new perspective** on the topic.
- If the original response explains "what happened," one variant should explain "why it happened," another should give a real-world analogy, and another should explore its impact.



Original Response:
{text}

Provide the responses as follows.
Augmented Responses:
1. ...
2. ...
3. ...
"""


# Generate 3 variations using combined augmentation techniques
def generate_augmented_text_gpt(text, bins, max_attempts=1):
    original_tokens = count_tokens(text)
    original_bin = get_bin(original_tokens, bins)

    prompt = AUGMENTATION_PROMPT.format(text=text)

    for attempt in range(max_attempts):
        messages = [
            {"role": "system", "content": "You are a helpful assistant for text augmentation. Provide only the modified response without repeating the prompt."},
            {"role": "user", "content": prompt}
        ]

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=5500
            )

            if not response or not response.choices:
                print("empty response")
                return [None]  

            augmented_responses = response.choices[0].message.content.strip().split("\n")
            augmented_responses = [resp[3:].strip() for resp in augmented_responses if resp.startswith(tuple("123"))]

            valid_responses = []
            for aug_text in augmented_responses:
                aug_tokens = count_tokens(aug_text)
                aug_bin = get_bin(aug_tokens, bins)

                if aug_bin == original_bin:  
                    valid_responses.append(aug_text)

            return valid_responses if valid_responses else [None]  

        except Exception as e:
            print(f"OpenAI API calling failed: {e}")

        time.sleep(1)

    print("Max attempts reached, skipping augmentation.")
    return [None]  


# Generate single augmentation using one technique
def augment_response_with_gpt(response, augmentation_type, bins, max_attempts=1):
    original_tokens = count_tokens(response)
    original_bin = get_bin(original_tokens, bins)

    for attempt in range(max_attempts):
        prompt = PROMPTS[augmentation_type].format(text=response)

        messages = [
            {"role": "system", "content": "You are a helpful assistant for text augmentation. Provide only the modified response without repeating the prompt."},
            {"role": "user", "content": prompt}
        ]

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=5500
            )

            if not response or not response.choices:
                print("empty response")
                return None  
            
            aug_response = response.choices[0].message.content.strip()
            aug_tokens = count_tokens(aug_response)
            aug_bin = get_bin(aug_tokens, bins)

            if aug_bin != original_bin: 
                print(f"Augmented response is in a different bin. Skipping.")
                return None

            return aug_response  
        except Exception as e:
            print(f"OpenAI API calling failed: {e}")

        time.sleep(1)

    print("Max attempts reached, skipping augmentation.")
    return None  


# Process one row of conversation data into multiple augmented variants
def process_single_row(row):
    try:
        messages = row["messages"]

        
        user_message = next((m["content"] for m in messages if m["role"] == "user"), None)
        if user_message:
            user_message = user_message.split("[RESPONSE A]")[0].strip()
            user_message = user_message.split("[RESPONSE B]")[0].strip()

        response_a = response_b = None
        for msg in messages:
            if "[RESPONSE A]" in msg["content"]:
                parts = msg["content"].split("[RESPONSE A]")
                if len(parts) > 1:
                    response_a = parts[1].split("[RESPONSE B]")[0].strip()
                    response_b = parts[1].split("[RESPONSE B]")[1].strip() if "[RESPONSE B]" in parts[1] else None

        assistant_choice = next((m["content"] for m in messages if m["role"] == "assistant"), None)
        results_all = []
        results_target = []

        response_pairs = [
            (response_a, response_b, "A", "T" if assistant_choice == "A" else "F", response_a_bins, response_b_bins),
            (response_b, response_a, "B", "T" if assistant_choice == "B" else "F", response_b_bins, response_a_bins)
        ]
        for response, matched_response, response_type, win_status, source_bins, target_bins in response_pairs:
            if response is None or matched_response is None:
                continue
            original_tokens = count_tokens(response)
            orig_bin_label = get_bin_label(original_tokens, source_bins, bin_labels)

            for key in PROMPTS.keys():
                aug_response = augment_response_with_gpt(response, key, source_bins)
                if aug_response is None:
                    continue
                aug_tokens = count_tokens(aug_response)
                aug_bin_label = get_bin_label(aug_tokens, source_bins, bin_labels)
                record = {
                    "question": user_message,
                    "response_type": response_type,
                    "original_response": response,
                    "augmented_response": aug_response,
                    "augmentation_type": key,
                    "winning": win_status,
                    "original bin": orig_bin_label,
                    "augmented bin": aug_bin_label,
                    "target bin": orig_bin_label,
                }
                results_all.append(record)
                if aug_bin_label == orig_bin_label:
                    results_target.append(record)

            combined_responses = generate_augmented_text_gpt(response, source_bins)
            if combined_responses:
                for idx, aug_response in enumerate(combined_responses):
                    if aug_response is None:
                        continue
                    aug_tokens = count_tokens(aug_response)
                    aug_bin_label = get_bin_label(aug_tokens, source_bins, bin_labels)
                    record = {
                        "question": user_message,
                        "response_type": response_type,
                        "original_response": response,
                        "augmented_response": aug_response,
                        "augmentation_type": f"combined_variant_{idx+1}",
                        "winning": win_status,
                        "original bin": orig_bin_label,
                        "augmented bin": aug_bin_label,
                        "target bin": orig_bin_label,
                    }
                    results_all.append(record)
                    if aug_bin_label == orig_bin_label:
                        results_target.append(record)
        return results_all, results_target
    except Exception as e:
        print(f"Error processing row: {e}")
        return ([], [])


# Augment dataset in parallel, saving full and matched-bin data
def augment_dataset_gpt_parallel(dataset, num_samples, max_workers=12):
    if isinstance(dataset, list):
        dataset = Dataset.from_list(dataset)
    sampled_data = dataset.shuffle(seed=2).select(range(num_samples))

    augmented_data_all = []
    augmented_data_target = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_row, row) for row in sampled_data]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Augmenting data"):
            all_records, target_records = future.result()
            if all_records:
                augmented_data_all.extend(all_records)
            if target_records:
                augmented_data_target.extend(target_records)

    df_all = pd.DataFrame(augmented_data_all)
    df_all.to_csv(os.path.join(SAVE_DIR, "augmented_data_all_length_fixed.csv"), index=False)

    df_target = pd.DataFrame(augmented_data_target)
    df_target.to_csv(os.path.join(SAVE_DIR, "augmented_data_target_bin_length_fixed.csv"), index=False)


# Augment partial slice of dataset (for batching)
def augment_dataset_gpt_parallel_partial(dataset, start_idx, end_idx, max_workers=12):
    if isinstance(dataset, list):
        dataset = Dataset.from_list(dataset)
    
    sub_dataset = dataset.select(range(start_idx, end_idx))
    augmented_data_all = []
    augmented_data_target = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_row, row) for row in sub_dataset]
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Augmenting [{start_idx}-{end_idx})"):
            all_records, target_records = future.result()
            if all_records:
                augmented_data_all.extend(all_records)
            if target_records:
                augmented_data_target.extend(target_records)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_suffix = f"{start_idx}_{end_idx}_{timestamp}"

    df_all = pd.DataFrame(augmented_data_all)
    df_all.to_csv(os.path.join(SAVE_DIR, f"augmented_data_all_length_fixed_{file_suffix}.csv"), index=False)

    df_target = pd.DataFrame(augmented_data_target)
    df_target.to_csv(os.path.join(SAVE_DIR, f"augmented_data_target_bin_length_fixed_{file_suffix}.csv"), index=False)

    print(f"[INFO] Saved batch {start_idx}-{end_idx}")



if __name__ == "__main__":
    total_size = 50000
    batch_size = 1000
    max_workers = 12

    for start_idx in range(0, total_size, batch_size):
        end_idx = min(start_idx + batch_size, total_size)

        existing_files = [
            f for f in os.listdir(SAVE_DIR)
            if f.startswith(f"augmented_data_all_length_fixed_{start_idx}_{end_idx}")
        ]
        if existing_files:
            print(f"[SKIP] Batch [{start_idx}-{end_idx}) already processed.")
            continue

        print(f"[INFO] Processing batch [{start_idx}-{end_idx})...")

        try:
            augment_dataset_gpt_parallel_partial(dataset, start_idx, end_idx, max_workers=max_workers)
        except Exception as e:
            print(f"[ERROR] Batch [{start_idx}-{end_idx}) failed: {e}")
            with open("failed_batches.txt", "a") as f:
                f.write(f"{start_idx},{end_idx}\n")
