from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)
model.load_state_dict(torch.load(Path(__file__).resolve().parents[1] / "data" / "mnist_mlp.pth", map_location="cpu", weights_only=True))
model.eval()

def preprocess_digit(frame):
    h, w = frame.shape[:2]

    # 화면 중앙 ROI(관심영역) 고정 
    size = min(300, h, w)
    y1 = h // 2 - size // 2
    y2 = y1 + size
    x1 = w // 2 - size // 2
    x2 = x1 + size

    roi = frame[y1:y2, x1:x2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    # 흰 종이에 검은 숫자 가정 (조명/배경 때문에 적응형 임계값)
    thr = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )

    # 숫자 덩어리(컨투어) 찾기
    contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return roi, None, (x1, y1, x2, y2)

    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 300:  # 너무 작은 노이즈 컷
        return roi, None, (x1, y1, x2, y2)

    x, y, bw, bh = cv2.boundingRect(c)

    digit = thr[y:y+bh, x:x+bw]

    # 정사각형 패딩 → 리사이즈 28x28
    dh, dw = digit.shape
    side = max(dh, dw)
    square = np.zeros((side, side), dtype=np.uint8)

    yoff = (side - dh) // 2
    xoff = (side - dw) // 2
    square[yoff:yoff+dh, xoff:xoff+dw] = digit

    resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)

    # 0~1 정규화 + (1,1,28,28) 텐서 형태
    tensor = torch.tensor(resized, dtype=torch.float32) / 255.0
    tensor = tensor.unsqueeze(0).unsqueeze(0)

    # ROI에 컨투어 박스 표시용 좌표(원본 프레임 기준으로 변환)
    box = (x1 + x, y1 + y, x1 + x + bw, y1 + y + bh)

    return roi, tensor, box  

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("웹캠 열기 실패")
    raise SystemExit

while True:
    ret, frame = cap.read()
    if not ret:
        break

    roi, tensor, box  = preprocess_digit(frame)

    pred_text = "None"
    if tensor is not None:
        with torch.no_grad():
            out = model(tensor)
            pred = int(torch.argmax(out, dim=1).item())
            pred_text = str(pred)

        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # 중앙 ROI 안내 박스
    h, w = frame.shape[:2]
    size = min(300, h, w)
    ry1 = h // 2 - size // 2
    ry2 = ry1 + size
    rx1 = w // 2 - size // 2
    rx2 = rx1 + size
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 255, 255), 2)

    cv2.putText(frame, "Pred: " + pred_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

    cv2.imshow("MNIST Webcam Digit", frame)




    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
