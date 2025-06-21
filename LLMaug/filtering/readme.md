### 기능 설명

- **crossencoder_finetune_and_filter.py**
    - `model/augmentation/augmented_data_target_bin_full_content_fixed.jsonl` (content-fixed)와  
      `model/augmentation/augmented_data_target_bin_length_fixed.jsonl` (length-fixed) 데이터를 활용해  
      CrossEncoder 모델을 binary classification(BCEWithLogitsLoss)으로 파인튜닝합니다.
    - 파인튜닝된 CrossEncoder로 content/length-fix 예제 각각에 대해 필터링을 수행합니다.
        - content-fix: 모델 점수가 0.5 이상인 샘플만 필터링
        - length-fix: 모델 점수가 0.5 미만인 샘플만 필터링
    - 최종 결과를 `sbert/crossencoder_filtered/filtered_content_fixed.jsonl`,  
      `sbert/crossencoder_filtered/filtered_length_fixed.jsonl`로 저장합니다.
- **crossencoder_eval.py**
  - crossencoder의 성능 평가 코드
 
    
### 실행 방법

1. **CrossEncoder 파인튜닝 및 필터링 일괄 실행**
    ```bash
    python crossencoder_finetune_and_filter.py
    ```
    - 학습된 모델과 결과 파일이 자동으로 생성됩니다.
      
2. **주요 결과물**
    - `sbert/crossencoder_finetuned/`: fine-tuned CrossEncoder 모델과 토크나이저
    - `sbert/crossencoder_filtered/filtered_content_fixed.jsonl`
    - `sbert/crossencoder_filtered/filtered_length_fixed.jsonl`

3. **평가 코드**
   - python crossencoder_eval.py

     
### 옵션 및 주의사항

- 입력 데이터 경로(`CONTENT_FIXED_DATA`, `LENGTH_FIXED_DATA`)는 스크립트 상단에서 필요에 따라 수정 가능합니다.
- CUDA가 없는 경우 CPU로도 실행되나, 속도 저하가 있습니다.
- 한 번 파인튜닝된 모델은 재학습 없이 바로 inference/filtering 단계만 실행할 수 있습니다(코드 수정 필요).
