# 5강 CNN 구조 설계

최상위 `.venv`, `requirements.txt`, `data/LSWMD.pkl` 공유. 각 파일을 F5로 개별 실행합니다. 더미 실습은 교재의 9개 출력 노드를 유지하며 실제 데이터 실습은 LabelEncoder로 클래스 수를 결정합니다. 6단원 Base2.py는 의도적으로 오류가 발생합니다.

| 파일 | PDF 페이지 | 내용 |
|---|---|---|
| `01_CNNArchitecture/Base1.py` | 16 | 모델 정의 |
| `01_CNNArchitecture/Base2.py` | 17–19 | 더미 Forward 및 파라미터 |
| `02_Conv2d/Base1.py` | 32 | Conv 기본 |
| `02_Conv2d/Base2.py` | 36–39 | 파라미터 통합 비교 |
| `02_Conv2d/Base3.py` | 35–38 | Padding 단독 |
| `02_Conv2d/Base4.py` | 35 | Stride 단독 |
| `02_Conv2d/Base5.py` | 35 | Feature map 시각화 (미학습 필터) |
| `03_Pooling/Base1.py` | 51 | Downsampling |
| `03_Pooling/Base2.py` | 52 | Stride |
| `03_Pooling/Base3.py` | 54–56 | Conv Pool |
| `03_Pooling/Base4.py` | 59–60 | 요소 수 비교 |
| `04_FullyConnected/Base1.py` | 73 | Flatten |
| `04_FullyConnected/Base2.py` | 74 | Linear |
| `04_FullyConnected/Base3.py` | 75–78 | 통합 |
| `04_FullyConnected/Base4.py` | 84 | Shape 추적 |
| `05_ModelCompletion/Base1.py` | 93–94 | 모델 및 Softmax 통합 |
| `05_ModelCompletion/Base2.py` | 98–99 | 파라미터 |
| `05_ModelCompletion/Base3.py` | 103 | 학습 추론 통합 |
| `05_ModelCompletion/Base4.py` | 93–97 | Logits 단독 |
| `05_ModelCompletion/Base5.py` | 94, 102 | Softmax 단독 |
| `05_ModelCompletion/Base6.py` | 103 | 학습 출력 Loss 단독 (업데이트 없음) |
| `05_ModelCompletion/Base7.py` | 103 | 추론 단독 |
| `05_ModelCompletion/Base8.py` | 101 | Forward 단계별 출력 |
| `06_ShapeDebugging/Base1.py` | 111–114 | Shape 추적 |
| `06_ShapeDebugging/Base2.py` | 116–118 | 의도적 오류 |
| `06_ShapeDebugging/Base3.py` | 119–120 | 오류 수정 |
| `06_ShapeDebugging/Base4.py` | 122–124 | 채널 및 Padding 변경 / 크기 계산 |
| `06_ShapeDebugging/Base5.py` | 125–126 | 연습 문제 정답 |
| `07_GradientFlow/Base1.py` | 134 | requires_grad |
| `07_GradientFlow/Base2.py` | 137 | Gradient |
| `07_GradientFlow/Base3.py` | 138–139 | 1 step |
| `07_GradientFlow/Base4.py` | 141–142 | 가중치 변화 |
| `07_GradientFlow/Base5.py` | 145–146 | 절댓값 평균 |
| `07_GradientFlow/Base6.py` | 147–149 | Gradient 시각화 |
| `07_GradientFlow/Base7.py` | 144 | Dead ReLU 비교 |
| `08_Optimization/Base1.py` | 162 | SmallCNN |
| `08_Optimization/Base2.py` | 163 | LargeCNN |
| `08_Optimization/Base3.py` | 165 | 요소 비교 |
| `08_Optimization/Base4.py` | 166 | no_grad |
| `08_Optimization/Base5.py` | 162–164, 170 | 채널별 파라미터 비교 |
| `08_Optimization/Base6.py` | 166, 170 | no_grad 시간 비교 (환경 의존) |
| `08_Optimization/Base7.py` | 168–170 (추가) | 4강 실제 데이터 연결 검증 (학습 없음) |

## 교재와 차이
- 4단원 Base3의 중복 정의 제거, Base4는 Shape 추적만 유지.
- 5단원 Base1/Base3 통합 예제 유지, Base4~8 단계별 분리.
- 7단원 Base5 경고를 반복문 내부로 수정. Gradient 평균과 절댓값 평균은 구분하며 임계값은 절대 기준이 아닙니다.
- 8단원 PDF 164페이지의 16배는 해당 전체 모델에 적용되지 않습니다. SmallCNN 8,313개, LargeCNN 47,049개 (약 5.66배).
- 실제 데이터 정확도 비교는 6강 학습 이후 진행합니다.
