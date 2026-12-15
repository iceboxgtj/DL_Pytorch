# 3강 웨이퍼 데이터 전처리

저장소 최상위 `DL_Pytorch` 폴더를 VS Code에서 열고 공통 `.venv`를 선택하세요. `python -m pip install -r requirements.txt`로 설치합니다. 3강 전용 모듈 설치는 필요하지 않습니다. 강사가 제공한 신뢰할 수 있는 `data/LSWMD.pkl` 파일을 최상위 data 폴더에 한 번만 배치합니다. 각 파일은 F5 독립 실행 가능합니다. 원본 PKL은 덮어쓰지 않습니다.

| PDF 페이지 | 폴더 | 실습 파일 |
|---|---|---|
| 1–35 | 01_DataAnalysis | pklSam1 (p8), pklSam2 (p10), pklSam3 (p11), pklSam4 (p12), pklSam5 (p13), pklSam6 (p15), pklSam7 (p18), pklSam8 (p21), pklSam9 (p24), pklSam10 (p26), datafileSamll (선택) |
| 36–71 | 02_Visualization | plt1 (p45), plt2 (p46), plt3 (p48), plt4 (p52), plt5 (p54), plt6 (p56), plt7 (p58), plt8 (p61), plt9 (p63), plt10 (p66), 추가 예제는 02_Visualization_Ex 참고 |
| 72–90 | 03_MissingValues | base1 (p77–81, 기존 종합), base2 (p82 이미지), base3 (p82 라벨), base4 (p83), base5 (p84), base6 (p85) |
| 91–108 | 04_ClassFiltering | class_distribution (p95/101), class_selection (p96–97), base1 (p102), Base2 (p103), base3 (p104) |
| 109–125 | 05_ClassBalancing | Base1 (p119), Base2 (p120), Base3 (p121), Base4 (p123), train_only_balancing (실무 추가) |
| 126–143 | 06_Resize | Base1–4 (p136–139), padding (p133) |
| 144–159 | 07_Normalization | Base1–4 (p151–154) |
| 160–174 | 08_TensorConversion | Base1 (p169), Base2 (p170–172), Base3 (p173), preprocessing_pipeline (종합 추가) |

## 교재 대비 변경 사항

- `[]` 및 중첩 빈 배열은 미라벨이며, `none`은 정상 클래스입니다. 실제 데이터의 문자열 라벨을 추출한 뒤 비교합니다. 원본 failureType은 보존합니다.
- 교재 p7/35의 Normal, Edge 등은 개념적 명칭입니다. 실제 제공 파일에서는 정상 `none`, 가장자리 결함 `Edge-Ring`과 `Edge-Loc`이 구분됩니다. 이진 분류 실습은 일관되게 `none`과 `Edge-Ring`을 선택합니다. 모든 결함을 한 클래스로 합친 것이 아닙니다.
- 교재 p15의 결함 샘플 필터링에서 미라벨을 제외합니다. 결함 비율의 분모는 라벨이 있는 샘플입니다.
- p19 그래프는 전체 데이터셋의 예시입니다. 실제 10,000행 샘플은 미라벨 7,889, 정상 1,806, 결함 305, 관측 클래스 8개입니다. 모든 데이터셋 클래스가 반드시 이 샘플에 나타나는 것은 아닙니다.
- p78–85: isnull()이 배열 내부의 빈 값을 검출하지 못하는 경우를 보여주고, 라벨 정규화 후 결측치 제거를 실습합니다.
- p66: uint8 차분의 언더플로우를 방지하기 위해 int16으로 바꾼 후 np.diff를 적용합니다. 모든 grayscale 웨이퍼 표시의 범위를 0~2로 고정합니다.
- p121: groupby().apply() 대신 groupby().sample()을 적용합니다. random_state=42로 재현 가능합니다.
- p124의 균형 조정 후 분리는 단순 균형 실습으로만 이해합니다. 실제 평가에서는 먼저 stratified train/test 분리 후 train에만 언더샘플링하고 test 분포를 유지합니다. 별도 예제 train_only_balancing.py와 최종 preprocessing_pipeline.py에 적용했습니다. 실제 공정 일반화 평가에서는 lotName 단위 그룹 분리도 고려해야 합니다.
- p137–140: INTER_NEAREST를 사용하여 원본 0/1/2 범주형 픽셀을 보존합니다. 정규화는 float32 / 2.0으로 처리합니다.
- p151의 파일명 표기는 Base2.py이지만 기존 실습 역할과 순서에 맞춰 Base1.py에서 정규화 전 범위를 확인합니다.
- 기존 2CH_Ex의 8개 예제는 `02_Visualization_Ex/plt4.py`~`plt11.py`로 별도 보존합니다. 기본 예제와 유사한 코드도 강의 당시의 추가 실습 구분을 유지합니다. 기존 결과 PNG는 재생성 가능하므로 제외합니다. 추가 plt11.py는 실행 시 같은 폴더에 edge.png를 생성합니다.

### 2단원 추가 예제

| 파일 | 내용 |
|---|---|
| plt4.py | 5개 클래스 시각화 |
| plt5.py | 특정 인덱스 및 축 눈금 |
| plt6.py | 전체/라벨 보유 분포 비교 |
| plt7.py | Center 평균 패턴 및 stack shape |
| plt8.py | 크기 분포 히스토그램 |
| plt9.py | 결함 무게중심 좌표 및 표시 |
| plt10.py | 두 번째 샘플의 세로 방향 차분 |
| plt11.py | 원본/가로/세로 차분 비교 및 PNG 저장 |
- datafileSamll.py는 선택 실습으로, data/LSWMD_Ori.pkl이 필요한 경우에만 실행합니다. 공통 LSWMD.pkl을 덮어쓰지 않고 LSWMD_sample.pkl을 생성합니다.

## 검증

Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, OpenCV 4.13.0, Matplotlib 3.10.8, PyTorch 2.10.0 CPU 환경에서 실제 10,000행 데이터로 기본 리빌드 51개 예제 실행 성공. 1개 원본 파일 필요 예제 제외. 그래프는 Agg 백엔드로 검증했으며 Windows GUI 표시 자체는 미검증입니다.

최종 통합 실습 결과: 학습 Tensor (156, 1, 28, 28), 테스트 Tensor (381, 1, 28, 28). 학습 라벨별 78개, 테스트 정상 362개/Edge-Ring 19개. 이미지 float32, 라벨 int64, 픽셀 0.0/0.5/1.0. 모델 학습은 다음 챕터에서 진행합니다.

추가 예제 8개도 실제 10,000행 데이터에서 Agg 백엔드로 개별 실행 성공했습니다. 최종 구성은 Python 58개(기본 50개 + 추가 8개), 원본 파일 필요 예제 1개 제외 총 57개 실행 검증입니다.
