import pandas as pd

# Load the input file
df = pd.read_json("intermediate/flip_analysis_openllama_with_original.jsonl", lines=True)

# Add a column to indicate whether the response type matches the original winning label
df["winning"] = df.apply(lambda row: "T" if row["original_winning"] == row["response_type"] else "F", axis=1)

# Preview for validation
print(df[["original_winning", "response_type", "winning"]].head())

# Save the updated dataframe (optional)
df.to_json("intermediate/flip_analysis_openllama_with_winning.jsonl", lines=True, orient="records", force_ascii=False)
print("Added 'winning' column and saved to intermediate/flip_analysis_openllama_with_winning.jsonl")
