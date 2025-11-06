# KoELECTRA 다중 감정 분류 모델 (최종 배포본)

## 개요
- 모델: `beomi/KcELECTRA-base-v2022`를 5가지 감정(공포, 놀람, 분노, 슬픔, 행복)에 대해 파인튜닝한 버전
- 데이터: 한국어 단발성 대화 데이터셋에서 중립·혐오 제외, 증강 후 학습 샘플 20,416개 / 검증 4,239개 / 테스트 4,251개
- 목적: 공포·놀람의 재현율을 높이며 전체 Macro F1 ≈ 0.74 수준 확보

## 학습 설정 요약
- 손실 함수: Focal Loss (α=0.25, γ=2.0) + 수동 클래스 가중치 (공포 1.35, 놀람 1.35, 분노 1.05, 슬픔 1.20, 행복 0.90)
- 하이퍼파라미터: 학습률 1.6e-5, epoch 6, batch size 16, gradient accumulation 2, cosine 스케줄, warmup 0.1
- 증강: 감정별 후렴 확률 조정 (공포 55%, 놀람 50%, 슬픔 45%, 분노 25%, 행복 20%)

## 성능 (테스트 세트)
| 감정 | Precision | Recall | F1 | Support |
|------|-----------|--------|----|---------|
| 공포 | 0.65 | 0.69 | 0.67 | 820 |
| 놀람 | 0.69 | 0.66 | 0.68 | 885 |
| 분노 | 0.78 | 0.83 | 0.81 | 850 |
| 슬픔 | 0.71 | 0.69 | 0.70 | 790 |
| 행복 | 0.89 | 0.84 | 0.87 | 906 |

- 정확도 0.7457 / Macro F1 0.7438
- 주 혼동: 공포↔슬픔, 놀람↔공포 (임계값 조정으로 완화)

## 임계값 (불확실 처리)
- 분석 파일: `threshold_analysis_prob_table.csv`, `threshold_analysis_grid_search.csv`
- 추천 임계값: 최대 확률 `t1 = 0.55`, 1‧2위 차이 `t2 = 0.10`
  - coverage ≈ 85%, accepted accuracy ≈ 0.80, 공포/놀람/슬픔 recall ≈ 0.63/0.55/0.63
- 서비스 코드 예시: `if (maxProb < 0.55 || maxProb - secondProb < 0.10) return undefined;`

## 포함 파일
- `classfier.py`: 파인튜닝, 평가, 임계값 분석, 인터랙티브 모드 지원
- `finetuned_kcelectra/`: 모델 가중치 및 토크나이저 (`config.json`, `model.safetensors`, `tokenizer_config.json`, `vocab.txt`, `special_tokens_map.json`)
- `threshold_analysis_*.csv`, `.npy`: 테스트 셋 softmax 분석 결과

## 사용 예시
```bash
python classfier.py --mode evaluate --model-path ./finetuned_kcelectra --dataset-path ./test_data.csv
python classfier.py --mode thresholds --model-path ./finetuned_kcelectra --dataset-path ./test_data.csv
python classfier.py --mode interactive
```

## 운영 팁
- undefined 반환율이 너무 높으면 t1/t2를 ±0.01씩 재조정
- 잘못 분류된 공포·놀람 문장 로그를 수집해 후처리 규칙이나 추가 미세조정을 계획
- 새 데이터 확보 시 `--mode finetune`으로 손쉽게 재학습 가능
