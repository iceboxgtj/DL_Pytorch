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

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    # 얇은 숫자 선이 사라지지 않도록 3x3 블러
    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
     )

    thr = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        5
    )

    # 끊긴 숫자 선 연결
    kernel = np.ones(
        (3, 3),
        dtype=np.uint8
    )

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
    box = None

    if len(contours) == 0:
        return (
            contour_frame,
            square,
            resized,
            tensor,
            contour_area,
            box
        )

    # --------------------------------------------------
    # 숫자로 사용할 수 있는 컨투어 필터링
    # --------------------------------------------------
    valid_contours = []

    roi_h, roi_w = thr.shape

    # ROI 가장자리에서 제외할 여백
    edge_margin = 10

    for c in contours:
        area = cv2.contourArea(c)

        x, y, bw, bh = cv2.boundingRect(c)

        # 너무 작은 잡음 제거
        if area < 30:
            continue

        # 가로·세로가 너무 작은 컨투어 제거
        if bw < 10:
            continue

        if bh < 15:
            continue

        # ROI 가장자리와 붙은 컨투어 제거
        if x <= edge_margin:
            continue

        if y <= edge_margin:
            continue

        if x + bw >= roi_w - edge_margin:
            continue

        if y + bh >= roi_h - edge_margin:
            continue

        # ROI 대부분을 차지하는 큰 컨투어 제거
        if bw > roi_w * 0.7:
            continue

        if bh > roi_h * 0.7:
            continue

        # 지나치게 가늘고 긴 컨투어 제거
        aspect_ratio = bw / float(bh)

        if aspect_ratio < 0.1:
            continue

        if aspect_ratio > 4.0:
            continue

        valid_contours.append(c)

    if len(valid_contours) == 0:
        cv2.putText(
            contour_frame,
            "No valid contour",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        return (
            contour_frame,
            square,
            resized,
            tensor,
            contour_area,
            box
        )

    # 필터를 통과한 컨투어 중 가장 큰 것 선택
    c = max(
        valid_contours,
        key=cv2.contourArea
    )

    contour_area = cv2.contourArea(c)

    # ROI 기준 바운딩 박스
    x, y, bw, bh = cv2.boundingRect(c)

    # --------------------------------------------------
    # 컨투어를 원본 프레임 좌표로 이동
    # --------------------------------------------------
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

    # 원본 프레임 기준 바운딩 박스 좌표
    box = (
        x1 + x,
        y1 + y,
        x1 + x + bw,
        y1 + y + bh
    )

    # 컨투어 바운딩 박스 표시
    cv2.rectangle(
        contour_frame,
        (box[0], box[1]),
        (box[2], box[3]),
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

    # --------------------------------------------------
    # 숫자 주변에 약간의 여백을 추가하여 잘라내기
    # --------------------------------------------------
    crop_padding = 5

    crop_x1 = max(
        0,
        x - crop_padding
    )

    crop_y1 = max(
        0,
        y - crop_padding
    )

    crop_x2 = min(
        roi_w,
        x + bw + crop_padding
    )

    crop_y2 = min(
        roi_h,
        y + bh + crop_padding
    )

    digit = thr[
        crop_y1:crop_y2,
        crop_x1:crop_x2
    ]

    # --------------------------------------------------
    # 얇은 숫자 선을 조금 두껍게
    # --------------------------------------------------
    dilate_kernel = np.ones(
        (3, 3),
        dtype=np.uint8
    )

    digit = cv2.dilate(
        digit,
        dilate_kernel,
        iterations=1
    )

    # --------------------------------------------------
    # 정사각형 패딩
    # 디버깅 화면 3번에 표시
    # --------------------------------------------------
    dh, dw = digit.shape

    side = max(dh, dw)

    square = np.zeros(
        (side, side),
        dtype=np.uint8
    )

    square_yoff = (side - dh) // 2
    square_xoff = (side - dw) // 2

    square[
        square_yoff:square_yoff + dh,
        square_xoff:square_xoff + dw
    ] = digit

    # --------------------------------------------------
    # MNIST와 비슷하게 긴 변을 20픽셀로 리사이즈
    # --------------------------------------------------
    if dh > dw:
        new_h = 20
        new_w = max(
            1,
            round(dw * 20 / dh)
        )
    else:
        new_w = 20
        new_h = max(
            1,
            round(dh * 20 / dw)
        )

    digit_20 = cv2.resize(
        digit,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    # --------------------------------------------------
    # 최종 28x28 중앙 배치
    # --------------------------------------------------
    resized = np.zeros(
        (28, 28),
        dtype=np.uint8
    )

    resized_xoff = (28 - new_w) // 2
    resized_yoff = (28 - new_h) // 2

    resized[
        resized_yoff:resized_yoff + new_h,
        resized_xoff:resized_xoff + new_w
    ] = digit_20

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

    return (
        contour_frame,
        square,
        resized,
        tensor,
        contour_area,
        box
    )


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

    # 원본 화면용
    original_frame = frame.copy()

    (
        contour_frame,
        square,
        resized,
        tensor,
        contour_area,
        box
    ) = preprocess_digit(frame)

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

        # --------------------------------------------------
        # 1번 Original 화면에 예측 결과 표시
        # --------------------------------------------------
        cv2.rectangle(
            original_frame,
            (10, 45),
            (250, 105),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            original_frame,
            "Prediction: " + pred_text,
            (20, 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        # 원본 화면에도 검출된 숫자 박스 표시
        if box is not None:
            bx1, by1, bx2, by2 = box

            cv2.rectangle(
                original_frame,
                (bx1, by1),
                (bx2, by2),
                (0, 255, 0),
                2
            )

        # 2번 화면에도 예측 결과 표시
        cv2.putText(
            contour_frame,
            "Pred: " + pred_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            2
        )

    else:
        # --------------------------------------------------
        # 숫자를 찾지 못한 경우
        # --------------------------------------------------
        cv2.rectangle(
            original_frame,
            (10, 45),
            (280, 105),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            original_frame,
            "Prediction: None",
            (20, 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2
        )

        cv2.putText(
            contour_frame,
            "Pred: None",
            (20, 40),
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

    if key == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()
