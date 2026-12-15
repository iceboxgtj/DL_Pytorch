import numpy as np

def pad_to_size(img, target_h, target_w, pad_value=0):
    h, w = img.shape

    pad_top = (target_h - h) // 2
    pad_bottom = target_h - h - pad_top
    pad_left = (target_w - w) // 2
    pad_right = target_w - w - pad_left
    if pad_top < 0 or pad_left < 0:
        raise ValueError("target size가 더 작음. crop 로직이 필요함.")
    return np.pad(
        img,
        ((pad_top, pad_bottom), (pad_left, pad_right)),
        mode="constant",
        constant_values=pad_value
    )

wafer_small = np.array([
    [0, 1, 1],
    [2, 2, 1],
    [0, 1, 0],
])

out = pad_to_size(wafer_small, 8, 8, pad_value=0)

print("원본 shape:", wafer_small.shape)
print("패딩 결과 shape:", out.shape)
print(out)
