# Data Augmentation Scripts

## 📄 File Description

- **gpt_fixing_content.py**  
  원본 데이터를 GPT로 *내용(Content)* 교정하여 증강 데이터셋(`augmented_data_target_bin_full_content_fixed.jsonl`)을 생성하는 스크립트입니다.

- **gpt_fixing_length.py**  
  원본 데이터를 GPT로 *길이(Length)* 교정하여 증강 데이터셋(`augmented_data_target_bin_length_fixed.jsonl`)을 생성하는 스크립트입니다.

- **file.py**  
  다양한 데이터 파일을 `fixing_length`용 `.jsonl` 파일로 변환하는 등, 전처리 작업을 담당합니다.

- **stat.py**  
  데이터셋의 통계 정보 분석 및 리포트를 출력하는 스크립트입니다.

---

## 📦 Output Files

- **augmented_data_target_bin_full_content_fixed.jsonl**  
  → 내용 교정이 완료된 증강 데이터셋

- **augmented_data_target_bin_length_fixed.jsonl**  
  → 길이 교정이 완료된 증강 데이터셋

---

## 🛠️ How to Use

1. **내용 교정 데이터셋 생성**: gpt_fixing_content.py

2. **길이 교정 데이터셋 생성**: gpt_fixing_length.py
 
3. **데이터 파일 변환 및 전처리**: file.py

4. **통계 분석 실행**: stat/stat.py
 

