"""Classifieur CNN de l'état des yeux (ouvert / fermé) appris sur des vignettes.

Extension « comparaison avec un classifieur CNN appris directement sur les
images des yeux ». Le même module sert à l'entraînement (cnn/train_eye_cnn.py)
et à l'inférence dans le pipeline temps réel (--eye-model cnn).
"""
from __future__ import annotations

import numpy as np

CLASSES = ["closed", "open"]          # même convention que le MRL Eye Dataset (0 = fermé)
INPUT_SIZE = 64


def normalize(img: np.ndarray) -> np.ndarray:
    """Standardisation par image : robuste aux variations d'éclairage / IR."""
    import cv2
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
        img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    x = img.astype(np.float32)
    return (x - x.mean()) / (x.std() + 1e-5)


def build_model():
    import torch.nn as nn

    def block(cin, cout, n=2):
        layers = []
        for i in range(n):
            layers += [nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1, bias=False),
                       nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        return layers + [nn.MaxPool2d(2)]

    return nn.Sequential(
        *block(1, 32), *block(32, 64), *block(64, 128, 1),   # 64 → 32 → 16 → 8
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 2))


class EyeStateCNN:
    def __init__(self, weights: str, device: str = "cpu"):
        import torch
        self.torch = torch
        self.device = device
        self.model = build_model().to(device)
        state = torch.load(weights, map_location=device)
        self.model.load_state_dict(state["model"] if "model" in state else state)
        self.model.eval()
        torch.set_num_threads(max(1, torch.get_num_threads() // 2))

    def predict_closed_prob(self, crops: list[np.ndarray]) -> np.ndarray:
        x = np.stack([normalize(c) for c in crops])[:, None]
        with self.torch.inference_mode():
            logits = self.model(self.torch.from_numpy(x).to(self.device))
            prob = self.torch.softmax(logits, dim=1)[:, 0]
        return prob.cpu().numpy()
