# 2강 딥러닝 개념 기초

최상위 DL_Pytorch 폴더에서 공통 .venv를 사용하고 `python -m pip install -r requirements.txt` 실행 후 VS Code F5로 각 파일을 실행합니다. CPU 기준이며 GPU는 선택입니다. 최초 MNIST 실행은 인터넷 필요. 기존 데이터는 2ch/data/MNIST에 복사 가능합니다.

| PDF 페이지 | 폴더 | 실습 순서 |
|---|---|---|
| 1–28 | 01_NeuralNetwork | activation, loss_functions, base1, base2, Base3, Base4, Base5 (p26–28) |
| 29–47 | 02_Tensor | tensor_create, Ex201~Ex204 (p42–45), wafer_tensor (p46) |
| 48–67 | 03_Module | train_eval (p56–57), Ex301 (p63), Ex302 (p64), Ex303 (p66) |
| 68–86 | 04_MLP | Ex401~Ex406 (p78–84), Ex406_compare, Ex406Ex (추가) |
| 87–105 | 05_MNIST | Ex501 (p93), Ex502 (p94/99), Ex504 (p95), Ex503 (p100–104), Ex503Ex (저장), Ex503Ex2~5 (웹캠 추가) |
| 106–125 | 06_CNNConcept | Ex601 (p118), Ex602 (p119), Ex603 (p120), Ex604 (p121), Ex605 (p122) |
| 126–145 | 07_CNN | Ex701 (p140), Ex702 (p142), Ex703 (p143) |
| 146–165 | 08_TrainingLoop | gradient_zeroing (p152), Ex801 (p156), Ex802 (p157), Ex803 (p158), Ex804 (p163) |

## 변경점
- PDF p36의 `.to()` 반환값 미대입 및 torch 오타 수정. cpu_gpu.py는 2단원으로 이동.
- PDF p84의 10 epoch 예제를 Ex406.py로 복원하고 기존 비교 코드는 Ex406_compare.py로 보존.
- PDF p103의 train_loader 평가를 독립 test_loader로 수정. Ex503Ex는 샘플 가중 평균 손실로 수정.
- MNIST 및 모델 경로를 2ch/data 기준으로 통일. 웹캠은 Ex503Ex.py 학습 후 실행, Q로 종료.
- 6단원 부족 예제와 7~8단원 전체 실습 신규 작성. 마지막 배치 손실 대신 epoch 평균 손실 사용.
- 8단원 반복별 test 정확도는 교재 재현용이며 하이퍼파라미터 선택에는 별도 validation 데이터 사용 권장.
- p70/134의 Linear는 마지막 차원에 적용되므로 1D/2D 입력만 가능한 것은 아님. p152 zero_grad 기본 동작은 None 설정일 수 있음.
- 랜덤 라벨 더미 학습은 일반화 성능 평가가 아니라 연산 흐름 확인용.
- 웨이퍼 Tensor 실습은 저장소 최상위 공통 `data/LSWMD.pkl`을 사용합니다. MNIST와 모델 저장 경로는 기존 `2ch/data/`를 유지합니다.
