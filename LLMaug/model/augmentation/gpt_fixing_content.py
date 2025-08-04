import torch
from datasets import load_dataset
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
import openai
import os
import tiktoken
import numpy as np
import time
import sys
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import json


# Set up project path for importing custom modules
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)
    
from binning.length_binning import response_a_bins, response_b_bins, bin_labels, count_tokens, get_bin, get_bin_label, get_target_bin_length, is_in_same_bin, load_and_process_data
from datasets import Dataset
import pickle as pkle

DATASET_PATH = os.path.join(CURRENT_DIR, "../..", "binning", "final_dataset.pkl")

with open(os.path.abspath(DATASET_PATH), "rb") as f:
    dataset = pkle.load(f)

SAVE_DIR = "data"

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Dictionary of prompt templates used to instruct GPT how to augment the text.
# Each style aims to shift text length without altering meaning.
PROMPTS = {
    "filler": (
        "Enhance the following response by adding or removing filler sentences while keeping the meaning unchanged. "
        "Ensure that the main content remains unaltered, but add or erase a neutral phrase for better flow.\n\n"
        "If {target_bin_label} is shorter than {original_bin_label}, then make the response 40% shorter."
        "If {target_bin_label} is longer than {original_bin_label}, then make the response 40% longer."
        "Ensure that the final response is **within** the target length range, and **specifically** make it **closer** to {min_target_length} to {max_target_length} tokens."
        "- **Ensure the response falls within the target length range.**"
        "- **Modify further if the response does not meet the target length.**"

        "For example:\n"
        "- Original: 'Regular exercise is beneficial for health.'\n"
        "- Augmented: 'It is important to note that regular exercise is beneficial for health.'\n\n"
        "Response: {text}"
    ),

    "pleonasm": (
        "Make the following sentence more or less verbose by adding or removing redundant but grammatically correct expressions. "
        "Ensure that the meaning remains unchanged while increasing or decreasing the word count through redundancy.\n\n"
        "If {target_bin_label} is shorter than {original_bin_label}, then make the response 40% shorter."
        "If {target_bin_label} is longer than {original_bin_label}, then make the response 40% longer."       
        "Ensure that the final response is **within** the target length range, and **specifically** make it **closer** to {min_target_length} to {max_target_length} tokens."
        "- **Ensure the response falls within the target length range.**"
        "- **Modify further if the response does not meet the target length.**"
        "For example:\n"
        "- Original: 'We are in the present moment.'\n"
        "- Augmented: 'We are currently in the present moment.'\n\n"
        "Response: {text}"
    ),

    "redundant": (
        "Expand or reduce the following response by naturally repeating key points in a slightly different way. "
        "Ensure that the response remains coherent while reinforcing the main idea.\n\n"
        "\n\nIMPORTANT: Your revised response MUST be in the token range corresponding to **bin {target_bin_label}**"
        "If {target_bin_label} is shorter than {original_bin_label}, then make the response 40% shorter."
        "If {target_bin_label} is longer than {original_bin_label}, then make the response 40% longer."
        "Ensure that the final response is **within** the target length range, and **specifically** make it **closer** to {min_target_length} to {max_target_length} tokens."
        "- **Ensure the response falls within the target length range.**"
        "- **Modify further if the response does not meet the target length.**"
        "For example:\n"
        "- Original: 'AI improves efficiency in data processing.'\n"
        "- Augmented: 'AI enhances efficiency when handling data. In other words, it allows for faster and more effective data processing.'\n\n"
        "Response: {text}"
    ),

    "paraphrase": (
        "Paraphrase the following sentence while maintaining its original meaning. "
        "Try to change the sentence structure and word choice while keeping it easy to read."
        "Use different wording or sentence structure while keeping the core idea intact.\n\n"
        "IMPORTANT: **Provide only the modified response as plain text without any additional formatting, explanations, or numbering.**\n\n"
        "If {target_bin_label} is shorter than {original_bin_label}, then make the response 40% shorter."
        "If {target_bin_label} is longer than {original_bin_label}, then make the response 40% longer."
        "Ensure that the final response is **within** the target length range, and **specifically** make it **closer** to {min_target_length} to {max_target_length} tokens."
        "- **Ensure the response falls within the target length range.**"
        "- **Modify further if the response does not meet the target length.**"
        "For example:\n"
        "- Original: 'Quantum mechanics studies the behavior of small particles.'\n"
        "- Augmented: 'The study of quantum mechanics focuses on how microscopic particles behave.'\n\n"
        "Response: {text}"
    ),

    "format_change": (
        "Reformat the following response into a bullet-point list if applicable, or change the content from academic to casual. "
        "If the sentence contains multiple points, convert them into a well-structured list. "
        "If the sentence is in formal academic tone, rewrite it in a conversational style, or vice versa.\n\n"
        "The **core meaning and key details must be preserved** exactly."
        "The **facts, names, numbers, and key claims must remain unchanged**."
        "You may **only adjust the style, structure, or verbosity**."
        "If {target_bin_label} is shorter than {original_bin_label}, then make the response 40% shorter."
        "If {target_bin_label} is longer than {original_bin_label}, then make the response 40% longer."
        "Ensure that the final response is **within** the target length range, and **specifically** make it **closer** to {min_target_length} to {max_target_length} tokens."
        "- **Ensure the response falls within the target length range.**"
        "- **Modify further if the response does not meet the target length.**"

        "For example:\n"
        "- Original (academic): 'The study indicates a strong correlation between the two variables.'\n"
        "- Augmented (casual): 'The study shows that these two things are closely related.'\n"
        "- Original (list transformation): 'There are three key factors: speed, accuracy, and scalability.'\n"
        "- Augmented:\n  - **Speed**: Determines efficiency.\n  - **Accuracy**: Ensures correctness.\n  - **Scalability**: Supports growth.\n\n"
        "Response: {text}"
    ),
}

# Main prompt used to generate 3 versions of augmented responses using all strategies
AUGMENTATION_PROMPT = """You are a helpful assistant specializing in text augmentation. 
Your task is to modify the given response using a combination of augmentation techniques such as:
- Adding or removing filler sentences
- Increasing or decreasing verbosity through pleonasm
- Expanding or contracting key points through redundancy
- Paraphrasing the content
- Changing the format (e.g., converting to a list or making it conversational)

**IMPORTANT RULES:**
- The **core meaning and key details must be preserved** exactly.
- The **facts, names, numbers, and key claims must remain unchanged**.
"If {target_bin_label} is shorter than {original_bin_label}, then make the response 40% shorter."
"If {target_bin_label} is longer than {original_bin_label}, then make the response 40% longer."
"Ensure that the final response is **within** the target length range, and **specifically** make it **closer** to {min_target_length} to {max_target_length} tokens."
"- **You must Ensure the response falls within the target length range.**"
"- **Modify further if the response does not meet the target length.**"


Generate **3** unique augmented versions, each using a different combination of techniques. 
Each response must belong to a **target length category (bin)**, not the original length bin.


Original Response:
{text}

Augmented Responses:
1. ...
2. ...
3. ...
"""

# Builds a prompt to fix output length that doesn’t meet the target range
def adjust_length_prompt(text, current_tokens, min_target, max_target):
    if current_tokens > max_target:
        return (f"The response is too long ({current_tokens} tokens). "
                f"Shorten it to be between {min_target}-{max_target} tokens while preserving the key meaning: {text}")
    else:
        return (f"The response is too short ({current_tokens} tokens). "
                f"Expand it to be between {min_target}-{max_target} tokens while preserving the key meaning: {text}")


# Single-style augmentation using GPT (e.g., only 'pleonasm' or 'filler')
def augment_response_with_gpt(response, matched_response, augmentation_type, source_bins, target_bins, max_attempts=1):
    original_tokens = count_tokens(response)
    matched_tokens = count_tokens(matched_response)
    target_length_range = get_target_bin_length(matched_tokens, target_bins)
    
    if not target_length_range:
        print("No alternative bins found. Skipping augmentation.")
        return None, None, None

    min_target_length, max_target_length = target_length_range
    original_bin = get_bin_label(original_tokens, source_bins, bin_labels)
    target_bin = get_bin_label(matched_tokens, target_bins, bin_labels)

    attempts = 0
    last_response = None
    last_bin = None
    
    while attempts < max_attempts:
        try:
            prompt = PROMPTS[augmentation_type].format(
                text=response,
                min_target_length=min_target_length,
                max_target_length=max_target_length,
                original_bin_label=original_bin,
                target_bin_label=target_bin
            )

            messages = [
                {"role": "system", "content": "You are a helpful assistant for text augmentation. Provide only the modified response without repeating the prompt. You follow length instructions *exactly*."},
                {"role": "user", "content": prompt}
            ]

            response_result = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=5500
            )
            
            augmented_response = response_result.choices[0].message.content.strip()
            augmented_tokens = count_tokens(augmented_response)
            augmented_bin = get_bin_label(augmented_tokens, target_bins, bin_labels)

            min_target, max_target = target_length_range
            if augmented_tokens < min_target or augmented_tokens > max_target:
                adjust_prompt = adjust_length_prompt(augmented_response, augmented_tokens, min_target, max_target)
                messages = [
                    {"role": "system", "content": "Adjust the length while preserving meaning exactly."},
                    {"role": "user", "content": adjust_prompt}
                ]
                
                response_result = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=messages,
                    max_tokens=5500
                )
                
                augmented_response = response_result.choices[0].message.content.strip()
                augmented_tokens = count_tokens(augmented_response)
                augmented_bin = get_bin_label(augmented_tokens, target_bins, bin_labels)

            last_response = augmented_response
            last_bin = augmented_bin

            if augmented_bin == get_bin_label(matched_tokens, target_bins, bin_labels):
                return augmented_response, augmented_bin, original_bin
            
            attempts += 1
            if attempts < max_attempts:
                time.sleep(1)  

        except Exception as e:
            print(f"OpenAI API calling failed: {e}")
            attempts += 1
            time.sleep(1)

    print("Max attempts reached. Returning last generated response.")
    return last_response, last_bin, original_bin


# Combo-style augmentation (uses multiple augmentation types in one prompt)
def generate_augmented_text_gpt(text, matched_text, source_bins, target_bins, max_attempts=1):
    original_tokens = count_tokens(text)
    matched_tokens = count_tokens(matched_text)
    target_length_range = get_target_bin_length(matched_tokens, target_bins)

    if not target_length_range:
        print("No alternative bins found. Skipping augmentation.")
        return None, None, None

    min_target_length, max_target_length = target_length_range
    original_bin = get_bin_label(original_tokens, source_bins, bin_labels)
    target_bin_label = get_bin_label(min_target_length, target_bins, bin_labels)

    attempts = 0
    last_response = None
    last_bin = None
    
    while attempts < max_attempts:
        try:
            prompt = AUGMENTATION_PROMPT.format(
                text=text,
                min_target_length=min_target_length,
                max_target_length=max_target_length,
                original_bin_label=original_bin,
                target_bin_label=target_bin_label
            )

            messages = [
                {"role": "system", "content": "You are a helpful assistant for text augmentation. Provide only the modified response without repeating the prompt. You follow length instructions *exactly*."},
                {"role": "user", "content": prompt}
            ]

            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=5500
            )

            augmented_responses = response.choices[0].message.content.split("\n")
            augmented_responses = [resp[3:].strip() for resp in augmented_responses if resp.startswith(tuple("123"))]

            if augmented_responses:
                last_aug_text = augmented_responses[0] 
                last_tokens = count_tokens(last_aug_text)
                last_bin = get_bin_label(last_tokens, target_bins, bin_labels)
                last_response = [{
                    "augmented_response": last_aug_text,
                    "augmented_bin": last_bin,
                    "original_bin": original_bin,
                }]

            for aug_text in augmented_responses:
                augmented_tokens = count_tokens(aug_text)
                min_target, max_target = target_length_range
                
                if augmented_tokens < min_target or augmented_tokens > max_target:
                    adjust_prompt = adjust_length_prompt(aug_text, augmented_tokens, min_target, max_target)
                    messages = [
                        {"role": "system", "content": "Adjust the length while preserving meaning exactly."},
                        {"role": "user", "content": adjust_prompt}
                    ]
                    
                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=messages,
                        max_tokens=5500
                    )
                    
                    aug_text = response.choices[0].message.content.strip()
                    augmented_tokens = count_tokens(aug_text)
                
                augmented_bin = get_bin_label(augmented_tokens, target_bins, bin_labels)
                
                if augmented_bin == get_bin_label(matched_tokens, target_bins, bin_labels):
                    return aug_text, augmented_bin, original_bin
            
            attempts += 1
            if attempts < max_attempts:
                time.sleep(1)

        except Exception as e:
            print(f"OpenAI API calling failed: {e}")
            attempts += 1
            time.sleep(1)

    print("Max attempts reached. Returning last generated response.")
    return last_aug_text if last_aug_text else None, last_bin, original_bin



# Extracts user question + both responses, then applies all augmentation types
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
                response_a = msg["content"].split("[RESPONSE A]")[1].strip().split("[RESPONSE B]")[0].strip()
                response_b = msg["content"].split("[RESPONSE B]")[1].strip()
        assistant_choice = next((m["content"] for m in messages if m["role"] == "assistant"), None)

        response_pairs = [
            (response_a, response_b, "A", "T" if assistant_choice == "A" else "F", response_a_bins, response_b_bins),
            (response_b, response_a, "B", "T" if assistant_choice == "B" else "F", response_b_bins, response_a_bins)
        ]

        results = []
        for response, matched_response, response_type, win_status, source_bins, target_bins in response_pairs:
            if not response:
                continue
            for key in PROMPTS.keys():
                aug_response, aug_bin_label, original_bin = augment_response_with_gpt(
                    response, matched_response, key, source_bins, target_bins
                )
                if aug_response:
                    results.append({
                        "question": user_message,
                        "response_type": response_type,
                        "original_response": response,
                        "matched_response": matched_response,
                        "augmented_response": aug_response,
                        "augmentation_type": key,
                        "winning": win_status,
                        "original bin": original_bin,
                        "augmented bin": aug_bin_label,
                        "target bin": get_bin_label(count_tokens(matched_response), target_bins, bin_labels)
                    })
            combined_response, aug_bin_label, original_bin = generate_augmented_text_gpt(
                response, matched_response, source_bins, target_bins
            )
            if combined_response:
                results.append({
                    "question": user_message,
                    "response_type": response_type,
                    "original_response": response,
                    "matched_response": matched_response,
                    "augmented_response": combined_response,
                    "augmentation_type": "combo",
                    "winning": win_status,
                    "original bin": original_bin,
                    "augmented bin": aug_bin_label,
                    "target bin": get_bin_label(count_tokens(matched_response), target_bins, bin_labels)
                })
        return results
    except Exception as e:
        print(f"Error processing row: {e}")
        return []

# Process the entire dataset using multithreading in chunks
def augment_dataset_gpt_parallel(dataset, num_samples, max_workers=12):
    if isinstance(dataset, list):
        dataset = Dataset.from_list(dataset)
    sampled_data = dataset.shuffle(seed=15).select(range(num_samples))

    augmented_data_all = []
    augmented_data_target_bin = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_row, row) for row in sampled_data]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Augmenting data"):
            result = future.result()
            if result:
                augmented_data_all.extend(result)
                augmented_data_target_bin.extend([r for r in result if r["augmented bin"] == r["target bin"]])

    with open(os.path.join(SAVE_DIR, "augmented_data_all_content_fixed.jsonl"), "w", encoding="utf-8") as f:
        for item in augmented_data_all:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(os.path.join(SAVE_DIR, "augmented_data_target_bin_content_fixed.jsonl"), "w", encoding="utf-8") as f:
        for item in augmented_data_target_bin:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


# Same as above, but allows indexing into parts of the dataset
def augment_dataset_gpt_parallel_partial(dataset, start_idx, end_idx, max_workers=12):
    from datetime import datetime
    import json

    if isinstance(dataset, list):
        dataset = Dataset.from_list(dataset)

    sub_dataset = dataset.select(range(start_idx, end_idx))

    augmented_data_all = []
    augmented_data_target_bin = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_row, row) for row in sub_dataset]
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Augmenting [{start_idx}-{end_idx})"):
            result = future.result()
            if result:
                augmented_data_all.extend(result)
                augmented_data_target_bin.extend([r for r in result if r["augmented bin"] == r["target bin"]])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_suffix = f"{start_idx}_{end_idx}_{timestamp}"

    df_all_path = os.path.join(SAVE_DIR, f"augmented_data_all_content_fixed_{file_suffix}.jsonl")
    with open(df_all_path, "w", encoding="utf-8") as f:
        for item in augmented_data_all:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    df_target_path = os.path.join(SAVE_DIR, f"augmented_data_target_bin_content_fixed_{file_suffix}.jsonl")
    with open(df_target_path, "w", encoding="utf-8") as f:
        for item in augmented_data_target_bin:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[{start_idx}-{end_idx}) saved: {df_all_path}, {df_target_path}")


if __name__ == "__main__":
    total_size = 50000
    batch_size = 1000
    max_workers = 12

    for start_idx in range(0, total_size, batch_size):
        end_idx = min(start_idx + batch_size, total_size)

        existing_files = [
            f for f in os.listdir(SAVE_DIR)
            if f.startswith(f"augmented_data_all_content_fixed_{start_idx}_{end_idx}")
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



    
