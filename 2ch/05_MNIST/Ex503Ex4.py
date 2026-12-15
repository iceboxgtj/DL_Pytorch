from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn


# --------------------------------------------------
# MNIST MLP 모델
# --------------------------------------------------
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

model.load_state_dict(
    torch.load(Path(__file__).resolve().parents[1] / "data" / "mnist_mlp.pth", map_location="cpu", weights_only=True)
)

model.eval()


# --------------------------------------------------
# 화면에 제목을 표시하는 함수
# --------------------------------------------------
def put_title(image, title):
    result = image.copy()

    cv2.rectangle(
        result,
        (0, 0),
        (result.shape[1], 35),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        result,
        title,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    return result


# --------------------------------------------------
# 디버깅 이미지를 BGR 영상으로 변환하는 함수
# --------------------------------------------------
def convert_to_bgr(image):
    if image is None:
        return None

    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    return image.copy()


# --------------------------------------------------
# 디버깅용 검은 화면 생성
# --------------------------------------------------
def make_empty_image(width, height, message):
    image = np.zeros((height, width, 3), dtype=np.uint8)

    cv2.putText(
        image,
        message,
        (20, height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    return image


# --------------------------------------------------
# 숫자 전처리
# --------------------------------------------------
def preprocess_digit(frame):
    h, w = frame.shape[:2]

    # 컨투어 및 ROI를 표시할 영상
    contour_frame = frame.copy()

    # 중앙 ROI 크기
    roi_size = 300

    y1 = h // 2 - roi_size // 2
    y2 = y1 + roi_size
    x1 = w // 2 - roi_size // 2
    x2 = x1 + roi_size

    # ROI 범위가 프레임 바깥으로 나가는 것을 방지
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)

    roi = frame[y1:y2, x1:x2]

    # 중앙 ROI 표시
    cv2.rectangle(
        contour_frame,
        (x1, y1),
        (x2, y2),
        (255, 255, 255),
        2
    )

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # 7x7 대신 3x3
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    thr = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            21,
            5
        )

    # 끊긴 숫자 선 연결
    kernel = np.ones((3, 3), np.uint8)

    thr = cv2.morphologyEx(
            thr,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=1
        )

    # 외곽 컨투어 검출
    contours, _ = cv2.findContours(
        thr,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # 기본 반환값
    square = None
    resized = None
    tensor = None
    contour_area = 0

    if len(contours) == 0:
        return contour_frame, square, resized, tensor, contour_area

    # 가장 면적이 큰 컨투어
    c = max(contours, key=cv2.contourArea)

    contour_area = cv2.contourArea(c)

    # 노이즈로 판단
    if contour_area < 300:
        cv2.putText(
            contour_frame,
            f"Noise Area: {int(contour_area)}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        return contour_frame, square, resized, tensor, contour_area

    # ROI 기준 바운딩 박스
    x, y, bw, bh = cv2.boundingRect(c)

    # 컨투어를 원본 프레임 좌표로 이동
    contour_global = c.copy()
    contour_global[:, :, 0] += x1
    contour_global[:, :, 1] += y1

    # 실제 컨투어 외곽선 표시
    cv2.drawContours(
        contour_frame,
        [contour_global],
        -1,
        (0, 255, 255),
        2
    )

    # 컨투어 바운딩 박스 표시
    cv2.rectangle(
        contour_frame,
        (x1 + x, y1 + y),
        (x1 + x + bw, y1 + y + bh),
        (0, 255, 0),
        2
    )

    # 컨투어 면적 표시
    cv2.putText(
        contour_frame,
        f"Contour Area: {int(contour_area)}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    # 컨투어 바운딩 박스 영역만 잘라내기
    digit = thr[y:y + bh, x:x + bw]

    # --------------------------------------------------
    # 정사각형 패딩
    # --------------------------------------------------
    dh, dw = digit.shape

    side = max(dh, dw)

    square = np.zeros(
        (side, side),
        dtype=np.uint8
    )

    yoff = (side - dh) // 2
    xoff = (side - dw) // 2

    square[
        yoff:yoff + dh,
        xoff:xoff + dw
    ] = digit

    # --------------------------------------------------
    # 28 x 28 리사이즈
    # --------------------------------------------------
    resized = cv2.resize(
        square,
        (28, 28),
        interpolation=cv2.INTER_AREA
    )

    # --------------------------------------------------
    # PyTorch 텐서 변환
    # --------------------------------------------------
    tensor = torch.tensor(
        resized,
        dtype=torch.float32
    ) / 255.0

    # (28, 28)
    # → (1, 28, 28)
    # → (1, 1, 28, 28)
    tensor = tensor.unsqueeze(0).unsqueeze(0)

    return contour_frame, square, resized, tensor, contour_area


# --------------------------------------------------
# 4개의 영상을 2 x 2로 합치는 함수
# --------------------------------------------------
def make_debug_canvas(
    original_frame,
    contour_frame,
    square,
    resized,
    panel_width=640,
    panel_height=480
):
    # --------------------------------------------------
    # 1. 원본 영상
    # --------------------------------------------------
    original_panel = cv2.resize(
        original_frame,
        (panel_width, panel_height)
    )

    original_panel = put_title(
        original_panel,
        "1. Original"
    )

    # --------------------------------------------------
    # 2. ROI + 컨투어 표시 영상
    # --------------------------------------------------
    contour_panel = cv2.resize(
        contour_frame,
        (panel_width, panel_height)
    )

    contour_panel = put_title(
        contour_panel,
        "2. ROI + Contour"
    )

    # --------------------------------------------------
    # 3. 정사각형 패딩 영상
    # --------------------------------------------------
    if square is None:
        square_panel = make_empty_image(
            panel_width,
            panel_height,
            "No digit detected"
        )
    else:
        square_bgr = convert_to_bgr(square)

        # 작은 숫자 영상을 크게 확대
        # 디버깅 화면이므로 픽셀 확인을 위해 INTER_NEAREST 사용
        square_panel = cv2.resize(
            square_bgr,
            (panel_width, panel_height),
            interpolation=cv2.INTER_NEAREST
        )

    square_panel = put_title(
        square_panel,
        "3. Square Padding"
    )

    # --------------------------------------------------
    # 4. 28 x 28 리사이즈 영상
    # --------------------------------------------------
    if resized is None:
        resized_panel = make_empty_image(
            panel_width,
            panel_height,
            "No resized image"
        )
    else:
        resized_bgr = convert_to_bgr(resized)

        # 28 x 28 픽셀 형태를 확인하기 위해 최근접 보간
        resized_panel = cv2.resize(
            resized_bgr,
            (panel_width, panel_height),
            interpolation=cv2.INTER_NEAREST
        )

    resized_panel = put_title(
        resized_panel,
        "4. Resized 28 x 28"
    )

    # 위쪽 두 영상
    top = np.hstack([
        original_panel,
        contour_panel
    ])

    # 아래쪽 두 영상
    bottom = np.hstack([
        square_panel,
        resized_panel
    ])

    # 2 x 2 형태로 결합
    canvas = np.vstack([
        top,
        bottom
    ])

    return canvas


# --------------------------------------------------
# 웹캠 실행
# --------------------------------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("웹캠 열기 실패")
    raise SystemExit


while True:
    ret, frame = cap.read()

    if not ret:
        print("웹캠 영상 읽기 실패")
        break

    # 완전히 아무것도 그리지 않은 원본 영상 보관
    original_frame = frame.copy()

    contour_frame, square, resized, tensor, contour_area = \
        preprocess_digit(frame)

    pred_text = "None"

    if tensor is not None:
        with torch.no_grad():
            out = model(tensor)

            pred = int(
                torch.argmax(
                    out,
                    dim=1
                ).item()
            )

            pred_text = str(pred)

        # 예측 결과 표시
        cv2.putText(
            original_frame,
            "Pred: " + pred_text,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            2
        )

        cv2.putText(
            contour_frame,
            "Pred: " + pred_text,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            2
        )

    else:
        cv2.putText(
            original_frame,
            "Pred: None",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            2
        )

        cv2.putText(
            contour_frame,
            "Pred: None",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            2
        )

    # 4개 영상 결합
    debug_canvas = make_debug_canvas(
        original_frame,
        contour_frame,
        square,
        resized,
        panel_width=480,
        panel_height=360
    )

    cv2.imshow(
        "MNIST Webcam Debug",
        debug_canvas
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
