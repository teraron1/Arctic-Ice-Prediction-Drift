import cv2
import numpy as np
import torch

from generativelib.preprocessing.base import Processor


class AdjustToContent(Processor):
    def process(self, image: np.ndarray) -> np.ndarray:
        coords = np.argwhere(image > 0)
        if coords.size == 0:
            return image

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0) + 1
        return image[y_min:y_max, x_min:x_max]


class RotateMask(Processor):
    def __init__(self):
        super().__init__()
        self._angle = 0.0

    def process(self, image: np.ndarray) -> np.ndarray:
        if image.dtype == bool:
            image = image.astype(np.uint8)

        ys, xs = np.where(image > 0)
        if len(xs) < 2:
            self._angle = 0.0
            return image

        pts = np.column_stack((xs, ys)).astype(np.int32)
        rect = cv2.minAreaRect(pts)
        (cx, cy), (w_rect, h_rect), rect_angle = rect

        angle = rect_angle + 90 if w_rect < h_rect else rect_angle
        if angle == 180:
            angle = 0
        self._angle = angle

        h, w = image.shape
        rotation_mat = cv2.getRotationMatrix2D((float(cx), float(cy)), float(angle), 1.0)
        rotation_mat = np.array(rotation_mat, dtype=np.float32)

        return cv2.warpAffine(# type: ignore
            image,
            rotation_mat,
            (int(w), int(h)),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0,)
        )


class TensorConverter(Processor):
    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device

    def process(self, image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(image).float().to(self.device)
        return tensor.unsqueeze(0) if tensor.ndim == 2 else tensor