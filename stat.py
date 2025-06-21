import pandas as pd

# 파일 경로
file_1 = "augmented_data_target_bin_length_fixed.jsonl"
file_2 = "../../sbert_length_fixed/final_length_fixed_mismatched.jsonl"

# JSONL 파일 개수 확인
length_file_1 = sum(1 for _ in open(file_1, 'r', encoding='utf-8'))
length_file_2 = sum(1 for _ in open(file_2, 'r', encoding='utf-8'))

print(length_file_1, length_file_2)
# 470587 421660
file_11 = "augmented_data_target_bin_full_content_fixed.jsonl"
file_21 = "../../sbert_content_fixed/final_content_fixed_matched.jsonl"

# JSONL 파일 개수 확인
length_file_11 = sum(1 for _ in open(file_11, 'r', encoding='utf-8'))
length_file_21 = sum(1 for _ in open(file_2, 'r', encoding='utf-8'))
# print(length_file_11)
print(length_file_11, length_file_21)
#474590

# import json

# jsonl_path = "augmented_data_target_bin_full_content_fixed.jsonl"  # 또는 target_bin_length_fixed.jsonl
# # jsonl_path_mismatched = "augmented_data_target_bin_length_fixed_mismatched.jsonl"  # 또는 target_bin_length_fixed.jsonl

# # 30개 row만 읽어서 리스트로 저장
# sample_rows = []

# with open(jsonl_path, 'r', encoding='utf-8') as f:
#     for i, line in enumerate(f):
#         if i >= 30:
#             break
#         sample_rows.append(json.loads(line))

# # 30개 row만 읽어서 리스트로 저장
# sample_rows2 = []

# # with open(jsonl_path_mismatched, 'r', encoding='utf-8') as f:
# #     for i, line in enumerate(f):
# #         if i >= 30:
# #             break
# #         sample_rows2.append(json.loads(line))




# #Pandas DataFrame으로 변환해서 보기 좋게 출력
# import pandas as pd
# df_sample = pd.DataFrame(sample_rows)
# print(df_sample.head(30))  # 또는 df_sample.to_csv("sample_output.csv", index=False) 로 저장 가능
# df_sample.to_csv("sample_output.csv", index=False)

# df_sample2 = pd.DataFrame(sample_rows2)
# print(df_sample2.head(30))  # 또는 df_sample.to_csv("sample_output.csv", index=False) 로 저장 가능
# df_sample2.to_csv("sample_output2.csv", index=False)

# # 470587 -> 73392