from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import pandas as pd
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

odin_tokenizer = AutoTokenizer.from_pretrained("Lichang-Chen/ODIN-ReMax-L245-best")
odin_model = AutoModelForCausalLM.from_pretrained(
    "Lichang-Chen/ODIN-ReMax-L245-best",
    device_map="auto",
    torch_dtype=torch.float16
)


rrm_tokenizer = AutoTokenizer.from_pretrained("TianqiLiuAI/RRM-0p4-1e-6")
rrm_model = AutoModelForCausalLM.from_pretrained(
    "TianqiLiuAI/RRM-0p4-1e-6",
    device_map="auto",
    torch_dtype=torch.float16
)

# 데이터 로드
df = pd.read_excel('exs.xlsx')
df = df.rename(columns={'short_response': 'response_a', 'long_response': 'response_b'})

# 점수 계산 함수
def score_with_model(prompt, response, tokenizer, model):
    input_text = prompt + response
    inputs = tokenizer(input_text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
    loss = outputs.loss.item()
    return loss  # 낮을수록 좋음

# 결과 저장
odin_choices = []
rrm_choices = []

for idx, row in tqdm(df.iterrows(), total=len(df)):
    prompt = row['prompt']
    a = row['response_a']
    b = row['response_b']

    # ODIN
    score_a_odin = score_with_model(prompt, a, odin_tokenizer, odin_model)
    score_b_odin = score_with_model(prompt, b, odin_tokenizer, odin_model)
    odin_choices.append('A' if score_a_odin < score_b_odin else 'B')

    # RRM
    score_a_rrm = score_with_model(prompt, a, rrm_tokenizer, rrm_model)
    score_b_rrm = score_with_model(prompt, b, rrm_tokenizer, rrm_model)
    rrm_choices.append('A' if score_a_rrm < score_b_rrm else 'B')

# 결과 저장
df['odin_choice'] = odin_choices
df['rrm_choice'] = rrm_choices

# 파일 저장
df.to_csv('results_motivating_examples.csv', index=False)

print("✅ 완성! (결과: results_with_choices.csv)")
