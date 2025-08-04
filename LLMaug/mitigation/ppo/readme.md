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

**실행 예시**:
```bash
python sharegpt.py
