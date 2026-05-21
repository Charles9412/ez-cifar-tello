from __future__ import annotations

import cv2
import numpy as np


CIFAR10_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR10_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def preprocess_frame(frame_bgr: np.ndarray, image_size: int, mode: str) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    image = resized.astype(np.float32)

    if mode == "divide_255":
        image /= 255.0
    elif mode == "cifar10_standard":
        image /= 255.0
        image = (image - CIFAR10_MEAN) / CIFAR10_STD
    elif mode == "none":
        pass
    else:
        raise ValueError(
            f"Unsupported preprocessing mode '{mode}'. "
            "Use one of: none, divide_255, cifar10_standard."
        )

    return np.expand_dims(image, axis=0)
