# DL_Pytorch

Python 3.13 기반 딥러닝 강의 실습 저장소입니다. 모든 챕터는 최상위 폴더의 `.venv` 및 `requirements.txt`를 공통으로 사용합니다.

## 공통 개발 환경 (Windows PowerShell)

저장소 최상위 `DL_Pytorch` 폴더에서 실행합니다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python 1ch/check_environment.py
code .
```

VS Code에서 Python 및 Python Debugger 확장을 설치하고 `Python: Select Interpreter`에서 `.venv/Scripts/python.exe`를 선택합니다. 각 실습 파일을 열고 F5로 실행합니다. 가상환경은 Git에 등록하지 않습니다. 이후 챕터에 필요한 모듈은 최상위 `requirements.txt`에서 통합 관리합니다.

- [1강 Python 및 머신러닝 워밍업](1ch/README.md)
- [2강 딥러닝 개념 기초](2ch/README.md)

2강부터 PyTorch와 torchvision을 사용합니다. 기존 가상환경에서 `python -m pip install -r requirements.txt`를 다시 실행하세요. CPU 실습 기준이며 CUDA 전용 설치는 선택 사항입니다.

## 공통 웨이퍼 데이터

강사가 제공한 신뢰할 수 있는 `LSWMD.pkl`을 저장소 최상위 `data/LSWMD.pkl`에 한 번만 복사합니다. 모든 챕터에서 이 경로를 공유합니다. 기존 `1ch/data/LSWMD.pkl`은 새 위치로 이동하세요. PKL 파일은 공개 저장소에 포함하지 않습니다. MNIST 및 챕터별 모델 파일은 기존 챕터별 경로를 유지합니다.

- [3강 웨이퍼 데이터 전처리](3ch/README.md)

- [4강 Dataset 제작 및 학습 전 검증](4ch/README.md)

- [5강 CNN 구조 설계](5ch/README.md)

- [6강 딥러닝 학습 루프 완성](6ch/README.md)

- [7강 CNN 심화 및 프로젝트 완성](7ch/README.md)
