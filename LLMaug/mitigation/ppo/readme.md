# 🧠 Supervised Fine-Tuning (SFT) Pipeline

이 디렉토리는 **Supervised Fine-Tuning (SFT)** 을 위한 전처리 및 학습 스크립트를 포함하고 있습니다.  
OpenLLaMA 또는 유사한 LLM 모델을 ShareGPT 데이터로 미세 조정할 수 있는 전체 흐름을 제공합니다.

---

## 📄 파일 구성

### 1. `sharegpt.py`

**역할**:  
원본 ShareGPT 데이터셋 (`ShareGPT_V3_unfiltered_cleaned_split.json`)을 **SFT 학습에 적합한 형식 (prompt-response pair)** 으로 변환합니다.

**작동 방식**:

- `"from": "human"` → 프롬프트 (prompt)
- `"from": "gpt"` → 응답 (response)
- 두 메시지를 하나의 학습 샘플로 결합
- 출력: `sharegpt.json` (SFT에 사용할 입력 JSON)

# sft.py - Supervised Fine-Tuning (SFT) 학습 스크립트 상세 설명

이 스크립트는 HuggingFace Transformers 라이브러리를 활용하여,  
ShareGPT 형식의 prompt-response 데이터를 기반으로 OpenLLaMA 모델을 Supervised Fine-Tuning 하는 전체 학습 파이프라인을 구현합니다.

---

## 주요 기능 및 구성

### 1. 환경 설정 및 CUDA 최적화

- `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"` 설정으로 CUDA 메모리 단편화를 방지해 메모리 사용 효율성 향상

### 2. 데이터 로딩 및 전처리

- `sharegpt.json` 파일을 로드하여 `datasets.Dataset` 형태로 변환
- 각 예제에 대해 `prompt`와 `response`를 아래 형식으로 결합하는 함수 `format_example` 실행

- 이후 토크나이저를 이용해 텍스트를 최대 길이 512 토큰으로 토큰화(패딩 및 자름 포함)

### 3. 데이터 분할

- 전체 데이터를 95% 학습용, 5% 평가용으로 분할 (`train_test_split`)

### 4. 모델 및 토크나이저 로딩

- `openlm-research/open_llama_3b` 모델과 대응 토크나이저를 `trust_remote_code=True` 옵션과 함께 로드
- 토크나이저의 `pad_token`을 `eos_token`으로 지정해 패딩 관련 문제 해결

### 5. Trainer 콜백 - NaN 검출

- 학습 중 파라미터에 NaN 발생 시 즉시 에러를 발생시켜 조기 중단하는 `CheckNaNCallback` 클래스 구현 및 등록

### 6. TrainingArguments 세팅

- 배치 크기: train/eval 각각 4  
- 평가 및 저장 주기: 5000 스텝  
- 학습 에포크: 2  
- 학습률: 5e-6  
- 옵티마이저: adamw_torch_fused  
- mixed precision: bf16 (bfloat16) 사용 (Ampere 이상 GPU 권장)  
- gradient accumulation steps: 4 (실질적 배치 사이즈 증가)  
- 로그 기록: TensorBoard 연동 및 10 스텝 단위로 기록  
- 최대 그래디언트 노름: 1.0  
- 저장 형식: safetensors 지원

### 7. 데이터 콜레이터

- `DataCollatorForLanguageModeling` (MLM 미사용) 사용, causal LM 학습용

### 8. Trainer 초기화 및 학습 시작

- 위 모든 요소들을 종합해 `Trainer` 객체 생성 및 `train()` 메서드 호출

### 9. 학습 종료 후 모델 저장

- 학습 완료 후 모델과 토크나이저를 `OUTPUT_DIR` 경로에 저장

---
