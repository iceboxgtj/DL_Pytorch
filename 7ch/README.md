# 7강 CNN 심화 및 프로젝트 완성

Python 3.13 / 루트 `.venv`, `requirements.txt`, `data/LSWMD.pkl` 공유. VS Code에서 Example, Extra 및 8단원 Base 파일을 F5로 실행하세요. 별도 설치 없음. `DL_EPOCHS` 환경 변수로 학습 횟수 단축 가능 (기본 5). 기존 실습은 `legacy/`에 원문 보존: 경로/체크포인트/클래스 순서 등이 옛 환경 기준이며 바로 실행 대상으로 보지 않습니다. 관련 없는 3개 파일은 `extras_unrelated/`에 보존했습니다.

새 실습의 평가용 데이터는 동일한 80:20 stratified split의 validation이며 최종 독립 test가 아닙니다. 학습이 필요한 실습에는 독립 실행을 위한 학습 코드가 포함됩니다. 저장 모델 기반 추론 예제는 제공된 `models/wafer_cnn_ori.pth`의 클래스 순서를 직접 사용합니다. 원본 5개 체크포인트는 제공 파일에서 CPU로 변환/재저장했습니다. 클래스 메타데이터 없는 두 파일은 정확한 라벨 순서가 확인되지 않아 신규 추론에 사용하지 않습니다. 기존 모델의 학습 데이터 범위는 확인되지 않아 성능 평가는 신규 학습 모델로 수행합니다. 새 체크포인트는 `models/generated/wafer_model.pth`에 저장됩니다. 신뢰할 수 있는 PKL만 읽으세요.

## PPT 실습 대응표

| 단원 | 파일 | 페이지 | 내용 |
|---|---|---|---|
| 1 | [Example01.py](01_BatchNormalization/Example01.py) | 9–12 | 기본 CNN |
| 1 | [Example02.py](01_BatchNormalization/Example02.py) | 13–15 | BatchNorm CNN |
| 1 | [Example03.py](01_BatchNormalization/Example03.py) | 16–19 | Conv와 BN 수치 비교 |
| 1 | [Example04.py](01_BatchNormalization/Example04.py) | 20–22 | 16장 Feature map |
| 1 | [Example05.py](01_BatchNormalization/Example05.py) | 23–26 | BN 유무 Loss 비교 |
| 1 | [Example06.py](01_BatchNormalization/Example06.py) | 27–30 | 채널별 평균 비교 |
| 2 | [Example01.py](02_AdaptiveAvgPool/Example01.py) | 42–44 | 원본 교재 예제 복원 |
| 2 | [Example02.py](02_AdaptiveAvgPool/Example02.py) | 45–47 | 원본 교재 예제 복원 |
| 2 | [Example03.py](02_AdaptiveAvgPool/Example03.py) | 48–49 | 원본 교재 예제 복원 |
| 2 | [Example04.py](02_AdaptiveAvgPool/Example04.py) | 50–57 | 원본 교재 예제 복원 |
| 2 | [Example05.py](02_AdaptiveAvgPool/Example05.py) | 58–62 | 원본 교재 예제 복원 |
| 2 | [Example06.py](02_AdaptiveAvgPool/Example06.py) | 63–69 | 웨이퍼 AdaptivePoolCNN |
| 2 | [Example07.py](02_AdaptiveAvgPool/Example07.py) | 70–74 | 최종 벡터 길이 비교 |
| 3 | [Example01.py](03_Dropout/Example01.py) | 88–92 | 기본 CNN |
| 3 | [Example02.py](03_Dropout/Example02.py) | 93–95 | Dropout CNN |
| 3 | [Example03.py](03_Dropout/Example03.py) | 96–99 | train 모드 |
| 3 | [Example04.py](03_Dropout/Example04.py) | 100–103 | eval 모드 |
| 3 | [Example05.py](03_Dropout/Example05.py) | 104–106 | 벡터 시각화 |
| 3 | [Example06.py](03_Dropout/Example06.py) | 107–114 | Dropout Loss 비교 |
| 3 | [Example07.py](03_Dropout/Example07.py) | 115–121 | 원본 교재 예제 복원 |
| 4 | [Example01.py](04_ModelPersistence/Example01.py) | 131–136 | 학습 모델 저장 |
| 4 | [Example02.py](04_ModelPersistence/Example02.py) | 137–140 | state_dict 항목 |
| 4 | [Example03.py](04_ModelPersistence/Example03.py) | 141–144 | 복원 |
| 4 | [Example04.py](04_ModelPersistence/Example04.py) | 145–148 | 저장 전후 파라미터 비교 |
| 4 | [Example05.py](04_ModelPersistence/Example05.py) | 149–152 | 더미 입력 예측 |
| 4 | [Example06.py](04_ModelPersistence/Example06.py) | 153–156 | 실제 샘플 예측 |
| 4 | [Example07.py](04_ModelPersistence/Example07.py) | 157–165 | 저장 복원 전체 흐름 |
| 5 | [Example01.py](05_Inference/Example01.py) | 176–179 | 더미 단일 예측 |
| 5 | [Example02.py](05_Inference/Example02.py) | 180–183 | 실제 단일 예측 |
| 5 | [Example03.py](05_Inference/Example03.py) | 184–186 | 예측 점수 벡터 |
| 5 | [Example04.py](05_Inference/Example04.py) | 187–189 | 단일 예측 함수 |
| 5 | [Example05.py](05_Inference/Example05.py) | 190–192 | 여러 단일 샘플 |
| 5 | [Example06.py](05_Inference/Example06.py) | 191–192 | 학습 추론 분리 |
| 5 | [Example07.py](05_Inference/Example07.py) | 193–197 | 예측 전용 스크립트 (기존 모델) |
| 6 | [Example01.py](06_ModelEvaluation/Example01.py) | 202–208 | 혼동행렬 |
| 6 | [Example02.py](06_ModelEvaluation/Example02.py) | 209–211 | 혼동행렬 숫자 |
| 6 | [Example03.py](06_ModelEvaluation/Example03.py) | 212–213 | 클래스별 Recall |
| 6 | [Example04.py](06_ModelEvaluation/Example04.py) | 214–216 | Precision Recall F1 |
| 6 | [Example05.py](06_ModelEvaluation/Example05.py) | 217–219 | Softmax |
| 6 | [Example06.py](06_ModelEvaluation/Example06.py) | 220–221 | Top-k |
| 6 | [Example07.py](06_ModelEvaluation/Example07.py) | 222–224 | Confidence |
| 6 | [Example08.py](06_ModelEvaluation/Example08.py) | 225–226 | 오분류 자동 탐색 |
| 7 | [Example01.py](07_ErrorAnalysis/Example01.py) | 237–246 | 오분류 1개 |
| 7 | [Example02.py](07_ErrorAnalysis/Example02.py) | 247–249 | 오분류 4개 |
| 7 | [Example03.py](07_ErrorAnalysis/Example03.py) | 250–253 | 오분류 확률 |
| 7 | [Example04.py](07_ErrorAnalysis/Example04.py) | 254–256 | 특정 실제 클래스 |
| 7 | [Example05.py](07_ErrorAnalysis/Example05.py) | 257–259 | 특정 혼동 조합 |
| 7 | [Example06.py](07_ErrorAnalysis/Example06.py) | 260–263 | 높은 Confidence |
| 7 | [Example07.py](07_ErrorAnalysis/Example07.py) | 264–268 | 낮은 Confidence |
| 7 | [Example08.py](07_ErrorAnalysis/Example08.py) | 269–272 | 오분류 패턴 요약 |
| 8 | [Base1_TrainEvaluateSave.py](08_FinalProject/Base1_TrainEvaluateSave.py) | 277–298 | 종합 학습 평가 저장 |
| 8 | [Base2_Inference.py](08_FinalProject/Base2_Inference.py) | 291–293 | 생성 모델 우선, 없으면 제공 모델 추론 (독립 실행) |

종합 추론은 생성 모델이 있으면 우선 사용하고, 없으면 제공 모델로 실행합니다. 7강 5단원 6번은 PPT에 번호가 생략되어 있어 학습/저장과 복원/추론을 분리한 추가 실습입니다.

## 추가 실습 (원본 통합/발전 예제에서 복원)

| 파일 | 내용 |
|---|---|
| [Extra01_BasicFeatureMaps.py](01_BatchNormalization/Extra01_BasicFeatureMaps.py) | 기본 CNN의 Conv1/2 특징 맵과 분포 (원본 base1.py) |
| [Extra02_BNHistograms.py](01_BatchNormalization/Extra02_BNHistograms.py) | Conv1/2와 BN1/2 히스토그램 및 특징 맵 (원본 base2.py) |
| [Extra03_ChannelMeans.py](01_BatchNormalization/Extra03_ChannelMeans.py) | 두 Conv 블록 채널별 평균 (원본 Base4.py) |
| [Extra04_TrainedBN.py](01_BatchNormalization/Extra04_TrainedBN.py) | 학습 후 BatchNorm 채널별 평균 (원본 Base4Ex.py) |
| [Extra01_FlattenMap.py](02_AdaptiveAvgPool/Extra01_FlattenMap.py) | Flatten 7x7 → 1x49 (원본 Base1Ex.py) |
| [Extra02_CombinedModels.py](02_AdaptiveAvgPool/Extra02_CombinedModels.py) | 두 모델의 특징 벡터 비교 통합 예제 (원본 Base6.py) |
| [Extra01_TrainedDropout.py](03_Dropout/Extra01_TrainedDropout.py) | 학습 모델의 Dropout 반복 통과/마스크 (원본 base1.py) |
| [Extra02_DeepCNNComparison.py](03_Dropout/Extra02_DeepCNNComparison.py) | 4개 Conv를 가진 CNN의 Dropout 비교 (원본 Base6.py) |
| [Extra03_VectorPlot.py](03_Dropout/Extra03_VectorPlot.py) | 기존 Dropout 벡터 그래프 (원본 BASE5.py) |
| [Extra01_WeightedLoss.py](04_ModelPersistence/Extra01_WeightedLoss.py) | 기존 Base1Ex2 가중치 손실/저장 |
| [Extra02_ETCUndersampling.py](04_ModelPersistence/Extra02_ETCUndersampling.py) | 기존 Base1Ex 희소 클래스 ETC 및 train 언더샘플링 |

5단원 예제 1~5, 7은 제공 체크포인트를 로드하며 학습하지 않습니다. 평가 목적의 6~7단원은 분리된 validation을 사용하여 신규 모델을 학습합니다. 기존 통합 예제의 원문은 legacy에 남아 있습니다.
