# 6강 — 파이썬 딥러닝 학습 루프 완성

Python 3.13 / 최상위 `.venv`, `requirements.txt`, `data/LSWMD.pkl` 공유. 각 파일은 다른 예제에 의존하지 않고 VS Code F5로 실행할 수 있습니다. 데이터 실습은 강사가 제공한 신뢰 가능한 PKL을 먼저 복사하세요. CPU 기준이며 추가 모듈은 없습니다. 기존 파일명은 유지하고 새 교재 복원 예제는 Step 또는 Base 파일로 분리했습니다.

## 실행 순서 및 교재 대응표

| 파일 | PDF 페이지 | 내용 |
|---|---|---|
| `01_TrainingLoop/Base1.py` | 12–19 | 기존 웨이퍼 통합 예제 (구조 유지) |
| `01_TrainingLoop/Base2.py` | 12–19 | 기존 웨이퍼 통합 예제 (구조 유지) |
| `01_TrainingLoop/Base3.py` | 12–19 | 기존 웨이퍼 통합 예제 (구조 유지) |
| `01_TrainingLoop/Step01_DataLoader.py` | 12 | DataLoader / 마지막 배치 |
| `01_TrainingLoop/Step02_Model.py` | 13–14 | 모델 및 Loss/Optimizer 정의 |
| `01_TrainingLoop/Step03_OneEpoch.py` | 15–16 | 독립 1 epoch 학습 |
| `01_TrainingLoop/Step04_Accuracy.py` | 17 | 정확도 계산 추가 |
| `01_TrainingLoop/Step05_TrainEval.py` | 4–9 | train/eval/no_grad 차이 |
| `01_TrainingLoop/Step06_MultiEpoch.py` | 18 | 다중 epoch 로그 |
| `02_LossVisualization/Base1.py` | 27–40 | 기존 웨이퍼 통합 예제 (구조 유지) |
| `02_LossVisualization/Base1Ex1.py` | 27–40 | 기존 웨이퍼 통합 예제 (구조 유지) |
| `02_LossVisualization/Base1Ex2.py` | 27–40 | 기존 웨이퍼 통합 예제 (구조 유지) |
| `02_LossVisualization/Base1Ex3.py` | 27–40 | 기존 웨이퍼 통합 예제 (구조 유지) |
| `02_LossVisualization/Base2.py` | 27–40 | 기존 웨이퍼 통합 예제 (구조 유지) |
| `02_LossVisualization/Step01_TrainLoss.py` | 31–34 | Train Loss 저장 및 그래프 |
| `02_LossVisualization/Step02_TrainValidation.py` | 35–37 | 분리된 검증 데이터 Loss |
| `02_LossVisualization/Step03_MovingAverage.py` | 29 | 이동 평균 독립 실습 |
| `02_LossVisualization/Step04_Overfitting.py` | 38–40 | 랜덤 라벨 50개 암기 / 독립 검증 |
| `03_Accuracy/Base1.py` | 49–55 | argmax 및 정답 비교 |
| `03_Accuracy/Base2.py` | 52–55 | 배치별 정확도 누적 |
| `03_Accuracy/Base3.py` | 57–65 | Train/Validation 정확도 통합 |
| `03_Accuracy/Base4.py` | 66 | 불균형 데이터 정확도 함정 |
| `04_ConfusionMatrix/Base0.py` | 74 | 기존 독립 기본 예제 |
| `04_ConfusionMatrix/Base1.py` | 74–84 | 기존 웨이퍼 통합 예제 (구조 유지) |
| `04_ConfusionMatrix/Step01_CollectPredictions.py` | 80–82 | 예측 수집 (미학습 모델, 구조 확인) |
| `04_ConfusionMatrix/Step02_ConfusionMatrix.py` | 83–84 | 고정 클래스 축과 혼동행렬 |
| `04_ConfusionMatrix/Step03_ClassMetrics.py` | 86–89 | 클래스별 precision/recall/F1 |
| `04_ConfusionMatrix/Step04_WeightedLoss.py` | 89 | 클래스 가중치 적용 독립 실습 |
| `04_ConfusionMatrix/base0_2.py` | 75 | 기존 독립 기본 예제 |
| `05_ErrorAnalysis/Base1.py` | 98–105 | 오분류 수집, 미학습 더미 모델 |
| `05_ErrorAnalysis/Base2.py` | 100, 106 | 오분류 이미지 3x3 시각화 |
| `05_ErrorAnalysis/Base3.py` | 103–106 | 학습 후 오분류 통합 (더미) |
| `05_ErrorAnalysis/Base4_Wafer.py` | 109–110 | 실제 웨이퍼 학습 및 오분류 시각화 |
| `06_LearningRateOptimizer/Base1.py` | 127–133 | 기존 웨이퍼 통합 예제 (구조 유지) |
| `06_LearningRateOptimizer/Base2.py` | 127–133 | 기존 웨이퍼 통합 예제 (구조 유지) |
| `06_LearningRateOptimizer/Step01_SingleLR.py` | 127–129 | 단일 학습률 학습 함수 |
| `06_LearningRateOptimizer/Step02_LRComparison.py` | 130–131 | 3개 학습률 비교 |
| `06_LearningRateOptimizer/Step03_OptimizerComparison.py` | 132–133 | 교재의 SGD/Adam 설정 비교 |
| `07_BatchSizeEpoch/Base1.py` | 150–153 | Batch 16/32/64 비교 및 시간 |
| `07_BatchSizeEpoch/Base2.py` | 154–155 | Epoch 5/10/20 비교 |
| `07_BatchSizeEpoch/Base3.py` | 147–148 | Early Stopping 및 최적 가중치 복원 |
| `07_BatchSizeEpoch/Base4.py` | 141–143 | 배치별 업데이트 횟수 |
| `08_ModelCapacity/Base1.py` | 173–180 | 기존 웨이퍼 통합 예제 (구조 유지) |
| `08_ModelCapacity/Step01_ParameterCount.py` | 164–168, 181 | 채널별 파라미터 개수 (bias 포함) |
| `08_ModelCapacity/Step02_ChannelComparison.py` | 173–179 | 채널 8/16/32 Loss/정확도/시간 비교 |

## 변경 사항 / 주의

- 기존 14개 파일 유지. 3·5·7단원 신규 복원. 기존 실제 웨이퍼와 교재 26×26 더미 예제를 별도로 유지합니다. 더미 라벨은 랜덤이므로 실제 일반화 성능을 의미하지 않습니다. 실제 웨이퍼는 28×28, 클래스 수는 데이터에서 결정합니다.
- 기존 80/20 분리의 반복 평가셋은 검증셋(val)으로 명시했습니다. 별도 최종 테스트셋은 확보하지 않았습니다. 교재 36/57페이지의 동일 데이터 재사용 예시는 신규 예제에서 독립 검증 데이터로 변경했습니다.
- 평균 Loss는 배치 수가 아닌 샘플 수로 계산합니다. 가중 CE는 실제 타깃 가중치 합을 분모로 사용합니다. 1단원 Base3 정확도 카운터는 epoch마다 초기화합니다.
- 원본 Base1Ex2/Ex3 및 6·8단원은 가중 손실을 선언하고 일반 CE로 덮어쓰던 코드가 있었습니다. 기본 비교는 원래 실제 동작인 일반 CE를 유지하고 4단원에 별도 가중 CE 예제를 추가했습니다.
- 6단원 실제 웨이퍼 LR 비교는 세 값, Optimizer 비교는 SGD와 Adam 모두 실행합니다. 기존 동일 lr=0.001 비교를 유지하며, 교재 설정(SGD 0.01/Adam 0.001)은 별도 Step 예제입니다. 실험 시작마다 seed를 초기화합니다.
- 2단원 Base1 → Ex1 → Ex2 → Ex3 모델 구조 변화(활성화/풀링/BN/Dropout/GAP)는 의도된 교육 단계로 보존합니다. 과적합은 파라미터 수만으로 단정하지 않습니다.
- 원본 30 epoch 등 기본값은 유지합니다. 빠른 실행 점검만 필요하면 PowerShell에서 `$env:DL_EPOCHS="1"` 설정 후 실행하고 `Remove-Item Env:DL_EPOCHS`로 복원합니다. 일부 예제는 이 설정을 사용하지 않습니다.
- 8단원 파라미터 개수는 bias를 포함하며, 실제 시간은 장비별로 다릅니다. PDF 원본은 수정하지 않습니다.
