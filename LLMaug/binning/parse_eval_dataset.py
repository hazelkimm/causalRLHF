import json

def extract_eval_fields(input_path, output_path):
    """Extract question, responses, and label fields for evaluation from JSONL"""

    data = []
    
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            messages = row["messages"]
            question, response_a, response_b, winning = None, None, None, None

            for msg in messages:
                if msg["role"] == "user" and "[RESPONSE A]" in msg["content"]:
                    parts = msg["content"].split("[RESPONSE A]")
                    question = parts[0].replace("[CONTEXT]", "").strip()
                    response_a = parts[1].split("[RESPONSE B]")[0].strip()
                    response_b = parts[1].split("[RESPONSE B]")[1].strip()
                elif msg["role"] == "assistant":
                    winning = msg["content"].strip()
            
            if all([question, response_a, response_b, winning]):
                data.append({
                    "question": question,
                    "response_a": response_a,
                    "response_b": response_b,
                    "winning": winning
                })

    # Save extracted fields to new JSONL file
    with open(output_path, "w", encoding="utf-8") as out:
        for item in data:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print(f"Saved {len(data)} evaluation rows to: {output_path}")

# Run extraction on final evaluation dataset
extract_eval_fields("final_eval_dataset.jsonl", "parse_eval_dataset.jsonl")
