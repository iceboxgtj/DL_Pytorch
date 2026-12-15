# 4강 Dataset 제작 및 학습 전 검증

저장소 최상위 DL_Pytorch에서 공통 Python 3.13 `.venv`를 사용합니다. `python -m pip install -r requirements.txt` 실행 후 `code .`으로 열고 Python 인터프리터를 선택하세요. 각 실습 파일은 F5로 독립 실행합니다. 강사가 제공한 신뢰할 수 있는 `data/LSWMD.pkl`을 사용합니다. 별도 모듈 설치는 필요 없습니다.

| PDF 페이지 | 폴더 | 실습 순서 |
|---|---|---|
| 1–18 | 01_TrainTestSplit | Base1 (p8–13), Base2 (stratify 비교), data_leakage (p7) |
| 19–37 | 02_LabelEncoding | Base1 (p23), Base2 (p24), Base3 (p28–29), Base4 (p30), Base5 (p31), Base6 (p33), Base6Ex (p34), base7 (p36) |
| 38–55 | 03_CustomDataset | dataset_basic (p42), Base1 (p53), Base2 (p55) |
| 56–74 | 04_DataLoader | base1 (p65), base2 (p67), drop_last (p62), shuffle_seed (p60–67) |
| 75–88 | 05_BatchValidation | Base1 (p82), Base2 (p84), validate_batches (p87) |
| 89–105 | 06_ShapeDebugging | channel_error (p93), Base1 / Base1Ex (p94), Base2 (p95), Base3 (p96), base4 (p101–105) |
| 106–117 | 07_DtypeDevice | Base1 (p107), label_dtype_error (p112), input_dtype_error (p107), device_check (p113–114) |
| 118–129 | 08_PreTrainingCheck | Base1 (p123–129, 더미), Base2 (p125–129, 실제 배치) |

## 변경 및 주의사항
- 기존 23개 파일 보존, 10개 독립 실습 추가. `8ch/Base1,py` 파일명 수정.
- 공통 데이터 경로, 28×28 INTER_NEAREST resize, float32 / 2.0, 빈 라벨 제거. 정상 `none`은 유효 클래스입니다.
- 실제 제공 10,000행 데이터에서 라벨 2,111개, 8개 클래스, Train 1,688 / Test 423 확인. 클래스 개수는 실제 파일에 따라 달라집니다. 더미 Base1은 8개 클래스 예시입니다.
- Base6은 학습 라벨로 인코더를 fit하고 Base6Ex는 사전 정의된 클래스 목록을 사용하는 교재 비교 실습입니다. 나머지 기존 코드의 전체 라벨 fit도 라벨 집합이 알려진 교육용 예시입니다. 실제 프로젝트에서는 train에서 fit하거나 고정 클래스 목록을 사용합니다.
- 픽셀 /2.0은 사전에 알려진 값 범위에 따른 고정 변환이므로 전체 데이터에 먼저 적용해도 통계적 fit으로 인한 누수는 없습니다. p7의 StandardScaler 예제는 train만 fit합니다.
- 6단원 Base1, Base2는 의도적으로 오류를 재현합니다. channel_error, label_dtype_error, input_dtype_error는 오류와 해결을 모두 출력합니다. Conv2d는 단일 (C,H,W) 입력도 지원하므로 p90–93의 3차원 오류는 배치 (N,H,W)가 채널로 잘못 해석되는 예제로 구체화했습니다.
- CrossEntropyLoss의 클래스 인덱스 방식은 long 라벨을 요구합니다. 확률 타깃 방식도 지원하지만 본 강의에서는 사용하지 않습니다.
- num_workers=0으로 Windows F5 호환을 우선합니다. shuffle은 순서만 바꾸며 클래스 균형을 보장하지 않습니다. 무작위 행 분리는 강의용이며 실제 공정 데이터에서는 lot 단위 분리 등 추가 검토가 필요합니다.
- 8단원은 실제 배치의 forward 및 loss만 검증하며 학습하지 않습니다.
- PDF의 오래된 pip 명령 대신 최상위 requirements.txt를 사용합니다. PDF 자체는 수정하지 않았습니다.

## 검증
Python 3.13.5 / torch 2.10.0+cpu / pandas 2.2.3 환경에서 실제 제공 데이터로 33개 스크립트 실행 완료. 의도적 오류 예제는 예상 오류 출력 확인. Matplotlib은 Agg 백엔드에서 검증했으며 Windows GUI와 CUDA 분기는 미검증입니다.
