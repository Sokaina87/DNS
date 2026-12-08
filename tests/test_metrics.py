import cv2
import numpy as np

from dms.landmarks import LEFT_EYE, RIGHT_EYE, MOUTH_CORNERS, MOUTH_VERTICAL, POSE_IDX
from dms.metrics import MODEL_3D, HeadPoseEstimator, ears, eye_aspect_ratio, mouth_aspect_ratio


def _eye(pts, idx, cx, cy, w, h):
    # p1 coin ext, p2/p3 haut, p4 coin int, p5/p6 bas
    pts[idx[0]] = (cx - w / 2, cy, 0)
    pts[idx[1]] = (cx - w / 6, cy - h / 2, 0)
    pts[idx[2]] = (cx + w / 6, cy - h / 2, 0)
    pts[idx[3]] = (cx + w / 2, cy, 0)
    pts[idx[4]] = (cx + w / 6, cy + h / 2, 0)
    pts[idx[5]] = (cx - w / 6, cy + h / 2, 0)


def test_ear_open_vs_closed():
    pts = np.zeros((478, 3), np.float32)
    _eye(pts, LEFT_EYE, 400, 200, 60, 18)
    _eye(pts, RIGHT_EYE, 240, 200, 60, 3)
    assert abs(eye_aspect_ratio(pts, LEFT_EYE) - 0.30) < 1e-5
    assert abs(eye_aspect_ratio(pts, RIGHT_EYE) - 0.05) < 1e-5
    l, r = ears(pts)
    assert l > r


def test_mar():
    pts = np.zeros((478, 3), np.float32)
    pts[MOUTH_CORNERS[0]] = (300, 400, 0)
    pts[MOUTH_CORNERS[1]] = (400, 400, 0)
    for a, b in MOUTH_VERTICAL:
        pts[a] = (350, 370, 0)
        pts[b] = (350, 430, 0)
    assert abs(mouth_aspect_ratio(pts) - 0.6) < 1e-5


def _project(rx, ry, rz, w=640, h=480):
    rvec = cv2.Rodrigues(cv2.Rodrigues(np.array([np.radians(rx), 0, 0]))[0]
                         @ cv2.Rodrigues(np.array([0, np.radians(ry), 0]))[0]
                         @ cv2.Rodrigues(np.array([0, 0, np.radians(rz)]))[0])[0]
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], float)
    img, _ = cv2.projectPoints(MODEL_3D, rvec, np.array([0, 0, 2500.0]), cam, np.zeros(4))
    pts = np.zeros((478, 3), np.float32)
    for i, p in zip(POSE_IDX, img.reshape(-1, 2)):
        pts[i, :2] = p
    return pts


def test_head_pose_frontal_and_sign():
    est = HeadPoseEstimator()
    p, y, r = est.estimate(_project(0, 0, 0), (480, 640))
    assert abs(p) < 2 and abs(y) < 2 and abs(r) < 2
    est.reset()
    p, _, _ = est.estimate(_project(20, 0, 0), (480, 640))
    assert 15 < p < 25, p          # tête vers le bas → pitch positif
    est.reset()
    _, _, r = est.estimate(_project(0, 0, 20), (480, 640))
    assert 15 < abs(r) < 25, r


def test_head_pose_no_drift_after_large_tilt():
    """Régression : après une forte inclinaison, la même image frontale doit redonner ~0°."""
    est = HeadPoseEstimator()
    for ang in (0, 30, 45, 30, 0):
        p, y, r = est.estimate(_project(0, 0, ang), (480, 640))
    assert abs(p) < 2 and abs(y) < 2 and abs(r) < 2, (p, y, r)


def test_wrap_deg():
    from dms.metrics import wrap_deg
    assert abs(wrap_deg(-181.2) - 178.8) < 1e-9
    assert abs(wrap_deg(359.0) + 1.0) < 1e-9
