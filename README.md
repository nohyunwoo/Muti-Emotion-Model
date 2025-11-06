# 🧠 KoELECTRA 기반 한국어 감정 분류 모델 (5 Emotion Classification)

## 📌 프로젝트 개요
이 프로젝트는 **KoELECTRA (beomi/KcELECTRA-base-v2022)** 모델을 기반으로  
한국어 단발성 대화 데이터셋을 학습하여 **5가지 감정(공포, 놀람, 분노, 슬픔, 행복)**을 분류합니다.  
데이터 전처리 단계에서 `중립`, `혐오` 등은 제거하여 감정 중심의 발화를 다룹니다.

---

## ⚙️ 주요 기능

| 기능 | 설명 |
|------|------|
| 🧹 **데이터 전처리 및 필터링** | 중립/기타 레이블 제거, 감정 라벨 정규화 |
| 🌱 **데이터 증강 (Advanced Augmentation)** | 감정별 후렴, 감탄사, 어미 변형 등 자연스러운 문장 생성 |
| ⚖️ **클래스 가중치 + Focal Loss** | 불균형/난이도 차이를 고려한 학습 |
| ⏹️ **Early Stopping** | 성능 향상 정체 시 조기 종료로 과적합 방지 |
| 🧪 **모델 평가** | Accuracy, Macro F1, 감정별 F1, 혼동 행렬 확인 |
| 📊 **임계값 탐색** | 예측 불확실 구간에 대한 coverage-정확도 균형 조정 |
| 💬 **실시간 감정 예측 모드** | 문장을 입력하면 예측 감정과 확률을 시각화 출력 |

---

## 🧾 감정 레이블

| 감정 | 설명 |
|------|------|
| 😱 공포 | 불안, 두려움, 긴장 등 |
| 😲 놀람 | 예기치 못한 상황에서의 당황/충격 |
| 😡 분노 | 화, 짜증, 분개하는 감정 |
| 😢 슬픔 | 상실감, 외로움, 우울감 |
| 😄 행복 | 즐거움, 만족감, 긍정 감정 |

---

## 🗂️ 프로젝트 구조

```
KoELECTRA/
 ├─ finetuned_kcelectra/        # 최신 학습 모델 + 토크나이저
 ├─ results/                    # Trainer 결과(로그·체크포인트)
 ├─ test_data.csv               # 테스트 데이터셋 (자동 저장)
 ├─ classfier.py                # 핵심 실행 스크립트
 └─ README.md                   # 바로 이 문서
```

*`Kcelectra_Last_Model/` 디렉터리는 공식 배포용 번들(모델+문서)을 보관하는 용도로 사용합니다.*

---

## 💻 실행 방법

### 1️⃣ 의존성 설치
```bash
pip install torch transformers pandas scikit-learn openpyxl
```

### 2️⃣ 학습 (Fine-tuning)
```bash
python classfier.py --mode finetune
```
- `한국어_단발성_대화_데이터셋.xlsx` 경로는 코드 내 `file_path`에서 지정
- 데이터 분할(70/15/15) + 증강 + Focal Loss 학습을 자동으로 진행
- 학습 완료 후 `./finetuned_kcelectra/`에 모델/토크나이저 저장

### 3️⃣ 평가 (Evaluation)
```bash
python classfier.py --mode evaluate
```
- `test_data.csv`를 사용해 최종 정확도, Macro F1, 감정별 F1, 혼동 행렬 출력

### 4️⃣ 임계값 탐색 (Threshold Analysis)
```bash
python classfier.py --mode thresholds
```
- 예측 확률 분포를 기반으로 `threshold_analysis_grid_search.csv` 생성
- coverage와 정확도의 타협점을 찾고, 앱의 불확실 처리 규칙에 활용

### 5️⃣ 실시간 감정 예측 (Interactive)
```bash
python classfier.py --mode interactive
```
- `문장 입력:` 후 감정과 신뢰도, 감정별 막대 그래프 출력

---

## 🧠 학습 기법 핵심 요약

| 항목 | 설명 |
|------|------|
| 🧩 Focal Loss (α=0.25, γ=2.0) | 어려운 예시에 더 큰 가중치를 부여해 학습 |
| 🎯 Class Weighting | 공포/놀람 등 어렵거나 데이터가 적은 클래스에 추가 가중 |
| 💡 Label Smoothing 0.03 | 지나친 확신 완화 → 일반화 성능 향상 |
| 🔄 Cosine Scheduler + Warmup 0.1 | 학습률 스케줄링으로 안정적인 학습 |
| 🌱 Emotion-specific Augmentation | 감정별 후렴·감탄사·어미 변형 확률 조절 |


---

## 📊 평가 결과

```
=== 테스트 세트 최종 평가 결과 ===
정확도: 0.7441
Macro F1: 0.7410

분류 리포트:
              precision    recall  f1-score   support
          공포       0.65      0.69      0.67       820
          놀람       0.69      0.66      0.68       885
          분노       0.78      0.83      0.81       850
          슬픔       0.71      0.69      0.70       790
          행복       0.89      0.84      0.87       906
```

> 최신 모델(로짓 편향 + 가중치 조정) 기준으로 Accuracy 0.7457 / Macro F1 0.7438 달성.

---

## 📝 임계값(Threshold) 추천

임계값 분석(`--mode thresholds`) 결과 상위 조합:

| t1 (최대 확률) | t2 (1‧2위 차이) | Coverage | Accuracy (accepted) |
|----------------|----------------|----------|---------------------|
| 0.55 | 0.10 | ≈ 0.85 | ≈ 0.80 |

따라서 API/앱 코드에서는 아래 기준을 사용 권장:
```ts
if (maxProb < 0.55 || maxProb - secondProb < 0.10) {
  return undefined;
}
```
필요 시 로그를 기반으로 ±0.01 단위로 조정해 불확실 처리 비율을 튜닝하세요.

---

## 📂 Git & 배포 유의사항

- 대용량 파일(`model.safetensors`, `*.csv`, `*.npy`)은 `.gitignore`로 제외
- 모델은 로컬 보관 또는 Hugging Face Hub/S3 등 외부 저장소 활용을 권장
- `.env` 파일은 Git에 올리지 않으며, 배포 환경에서만 설정
- 배포 시에는 `Kcelectra_Last_Model/` 폴더(README, classfier.py, finetuned_kcelectra 포함)를 통째로 전달
- 배포 주소: https://huggingface.co/hyunwoo1107/Multi_Emotion_Model
---

## 🧰 참고 리소스
- 모델: [beomi/KcELECTRA-base-v2022](https://huggingface.co/beomi/KcELECTRA-base-v2022)
- 데이터: AI Hub `한국어 감정 정보가 포함된 단발성 대화 데이터셋`
- 주요 라이브러리: Hugging Face Transformers, PyTorch, scikit-learn, pandas

---

## 👨‍💻 Author
**노현우 (Hyunwoo No)**  
📧 Email: zz47911919@gmail.com  
🏫 충북대학교 소프트웨어학부 인공지능전공

---

필요한 개선이나 궁금한 점이 있으면 TODO 혹은 이슈로 남겨주세요. 즐거운 감정 분류 개발 되세요! 😊
