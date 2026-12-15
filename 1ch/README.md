# 1강 Python 기초 리빌드 & 머신러닝 워밍업

Windows PowerShell (1ch 폴더에서 실행):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_environment.py
```
VS Code에서 `1ch` 폴더를 열고 Python 및 Python Debugger 확장을 설치합니다. Python 인터프리터를 `.venv/Scripts/python.exe`로 선택한 다음, 실행할 `.py` 파일을 열고 F5를 누릅니다. `.vscode/launch.json`은 현재 파일을 직접 실행하도록 구성했습니다.
실제 웨이퍼 실습은 `data/LSWMD.pkl`이 필요합니다. 원본은 강사에게 제공받아 `1ch/data/`에 복사합니다. 공개 저장소에는 데이터 재배포 권한이 확인되지 않아 원본 PKL을 포함하지 않습니다. 데이터 포함 배포용 ZIP은 별도로 제공할 수 있습니다. `03_Pandas/datafileSamll.py`는 선택 실습으로 1.95GB 원본 파일을 별도로 필요로 합니다.

| PDF 페이지 | 폴더 | 실행 순서 |
|---|---|---|
| 1–20 | 01_Python | 01~07, testfunc/testmain (p9), pandasTest (p12), 08~10 |
| 21–68 | 02_NumPy | base1, base2, num_add, num_speed, num_add2, num_zero, num_chshape, num_mean_std, num_normal2, num_argmax2, argmax, num_wafer, normal, num_flatten, num1~num10 |
| 69–93 | 03_Pandas | base1~base7, dropna, base8~base9, wafer_labels |
| 94–144 | 04_OpenCV | base1~base12, opSam1~opSam10 |
| 145–164 | 05_KNN | base1~base7, baseEx |
| 165–191 | 06_SVM | svc_init, base1~base8 |
| 192–212 | 07_RandomForest | base1, base3, base2, base4~base9, tree_counts(추가) |
| 213–242 | 08_ModelComparison | base1~base11 |

## 교재와 달라진 부분
- 실제 웨이퍼 값 0=배경, 1=정상, 2=결함 (PDF p91 설명과 다름). 범주형 값 resize는 INTER_NEAREST; 기존 /255 정규화를 /2로 수정. RandomForest와 비교 단원의 기존 Min-Max는 유지.
- 중첩 배열 라벨을 문자열로 변환하고 빈 배열을 제거. 정상 클래스 `none`은 유지.
- PDF p46의 전체 배열 기준 결함 비율은 유지하며, 실제 다이 기준 비율과 구별합니다.
- SVM 확장자 수정, 중복 파일 제외, RandomForest 평가 단계와 중요도 단계 분리, 오분류 인덱스 수정.
- 교재의 파일명 오탈자 및 대소문자 차이는 실제 소스명을 기준으로 합니다.

## 실습 파일명 상세 안내

- `01_Python`: 변수(p3), 리스트(p4), 딕셔너리(p5), 조건문(p6), 반복문(p7), 함수(p8), 모듈(p9~11), CSV(p12), 전처리(p16), epoch(p17), 실험 자동화(p18~19). `testfunc.py`, `testmain.py`는 기존 모듈 예제입니다.
- `02_NumPy`: `base1.py` p23, `base2.py` p25~26, `num_add.py` p27, `num_speed.py` p28, `num_add2.py` p29~30, `num_zero.py` p32, `num_chshape.py` p33~34, `num_mean_std.py` p35, `num_normal2.py` p36, `num_argmax2.py` p37, `argmax.py` p38, `num_wafer.py` p39(0/1 이진 예제), `normal.py` p40, `num_flatten.py` p41, `num1.py`~`num10.py` p42~64.
- `03_Pandas`: `base1.py` p71, `base2.py` p73, `base3.py` p75, `base4.py` p76, `base5.py` p79~80, `base6.py` p82~84, `base7.py` p85, `dropna.py` p86, `wafer_labels.py` p89(중첩 빈 라벨 제거), `base8.py` p90, `base9.py` p91.
- `04_OpenCV`: `base1.py`~`base12.py` p96~107, `opSam1.py`~`opSam10.py` p108~130. `opSam1Ex.py`, `opSamTest.py`는 추가 실습.
- `05_KNN`: `base1.py` p147, `base2.py` p150~152, `base3.py` p153, `base4.py` p156, `base5.py` p157, `base6.py` p158, `base7.py` p159~160, `baseEx.py` p161.
- `06_SVM`: `svc_init.py` p173, `base1.py` p174(XOR), `base2.py` 결정경계 시각화 추가, `base3.py` p178, `base4.py` p179~180, `base5.py` p181, `base6.py` p182, `base7.py` p183~184, `base8.py` p185.
- `07_RandomForest`: `base1.py` p197, `base3.py` p198, `base2.py` p199(PDF 파일명 순서 유지), `base4.py` p201, `base5.py` p202, `base6.py` p203, `base7.py` p204, `base8.py` p205~207, `base9.py` p208, `tree_counts.py` 추가 실험.
- `08_ModelComparison`: `base1.py`~`base11.py` p220~240, Step 1~11 순서.

## 데이터 주의사항

실제 제공본의 총 10,000행 가운데 라벨이 비어 있는 행은 7,889개입니다. 라벨 정리 후 상위 2개 클래스는 `none`(1,806개), `Edge-Ring`(97개)입니다. 정상만 예측해도 약 94.9%의 정확도가 나올 수 있으므로 혼동 행렬, Recall, F1을 함께 확인합니다. KNN/SVM과 RandomForest의 단원별 전처리 차이는 교재에 따라 일부 유지했습니다. 8단원에서는 세 모델이 동일 데이터와 동일 분할을 사용합니다.
