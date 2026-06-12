"""
predictor.py  –  Runtime ASL letter predictor.

Uses MediaPipe Hands to extract 21 3-D landmarks from a webcam frame,
then runs the trained Random Forest (asl_model.pkl) for classification.
Falls back to a rule-based classifier if the pkl is not found.
"""

import cv2
import math
import numpy as np
import mediapipe as mp
from pathlib import Path
from collections import deque

try:
    import joblib
    _HAS_JOBLIB = True
except ImportError:
    _HAS_JOBLIB = False

MODEL_PATH = Path(__file__).parent / "asl_model.pkl"

_mp_hands = mp.solutions.hands


# ──────────────────────────────────────────────────────────
# Main predictor class
# ──────────────────────────────────────────────────────────
class ASLPredictor:
    """Stateful predictor: keeps a MediaPipe session open."""

    def __init__(self):
        self._hands = _mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.70,
            min_tracking_confidence=0.50,
        )
        self._model = self._load_model()
        self._history: deque = deque(maxlen=5)
        mode = "trained RF model" if self._model else "rule-based fallback"
        print(f"[ASLPredictor] Ready using {mode}.")

    # ----------------------------------------------------------
    def _load_model(self):
        if _HAS_JOBLIB and MODEL_PATH.exists():
            try:
                m = joblib.load(MODEL_PATH)
                print(f"[ASLPredictor] Loaded {MODEL_PATH.name}")
                return m
            except Exception as e:
                print(f"[ASLPredictor] Model load failed: {e}")
        return None

    def reload_model(self):
        """Call after training to hot-swap the model."""
        self._model = self._load_model()

    # ----------------------------------------------------------
    def predict(self, frame: np.ndarray):
        """
        Args:
            frame: BGR numpy array from OpenCV / webcam.
        Returns:
            (letter, confidence)  or  (None, 0.0) if no hand found.
        """
        if frame is None:
            return None, 0.0

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self._hands.process(rgb)

        if not res.multi_hand_landmarks:
            return None, 0.0

        lm = res.multi_hand_landmarks[0].landmark

        if self._model is not None:
            letter, conf = self._predict_ml(lm)
        else:
            letter, conf = self._predict_rules(lm), 0.80

        # Smooth over last 5 frames
        self._history.append(letter or "")
        counts: dict = {}
        for g in self._history:
            if g:
                counts[g] = counts.get(g, 0) + 1
        if counts:
            best, cnt = max(counts.items(), key=lambda kv: kv[1])
            if cnt >= 2:
                return best, conf
        return letter, conf

    # ----------------------------------------------------------
    def _lm_to_features(self, lm) -> np.ndarray:
        pose = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
        feats = list(pose.flatten())
        wrist = pose[0]
        for tip in [4, 8, 12, 16, 20]:
            feats.append(float(np.linalg.norm(pose[tip] - wrist)))
        for a, b in [(4, 8), (8, 12), (12, 16), (16, 20), (4, 12)]:
            feats.append(float(np.linalg.norm(pose[a] - pose[b])))
        feats.append(float(np.linalg.norm(pose[4] - pose[5])))
        return np.array(feats, dtype=np.float32)

    def _predict_ml(self, lm):
        feats = self._lm_to_features(lm)
        proba = self._model.predict_proba([feats])[0]
        idx = int(np.argmax(proba))
        return self._model.classes_[idx], float(proba[idx])

    # ----------------------------------------------------------
    # Rule-based fallback (all 26 letters)
    # ----------------------------------------------------------
    def _predict_rules(self, lm) -> str:
        def _up(tip, pip):   # finger extended upward
            return lm[tip].y < lm[pip].y

        def _dist(i, j):
            return math.hypot(lm[i].x - lm[j].x, lm[i].y - lm[j].y)

        idx  = _up(8,  6)
        mid  = _up(12, 10)
        ring = _up(16, 14)
        pink = _up(20, 18)
        # Thumb: extended if tip is clearly away from index MCP
        thumb = _dist(4, 5) > _dist(3, 5) * 1.1

        ext = sum([idx, mid, ring, pink])
        ti  = _dist(4, 8)     # thumb–index tip
        im  = _dist(8, 12)    # index–middle tip

        # ── 4 fingers up ──────────────────────────
        if ext == 4:
            return 'B'

        # ── 3 fingers up ──────────────────────────
        if idx and mid and ring and not pink:
            return 'W'
        if mid and ring and pink and not idx:
            return 'F' if ti < 0.08 else 'W'

        # ── 2 fingers up ──────────────────────────
        if idx and mid and not ring and not pink:
            if im > 0.07:
                return 'V'
            if thumb:
                return 'K'
            return 'U'
        if idx and ring and not mid and not pink:
            return 'R'   # crossed approximation

        # ── Only index up ─────────────────────────
        if idx and not mid and not ring and not pink:
            if thumb:
                return 'L'
            if ti < 0.09:
                return 'D'
            return 'G'

        # ── Only pinky up ─────────────────────────
        if not idx and not mid and not ring and pink:
            return 'Y' if thumb else 'I'

        # ── Pinky + thumb ─────────────────────────
        if pink and thumb and not idx and not mid and not ring:
            return 'Y'

        # ── Two fingers (index+middle) sideways ───
        if idx and mid and not ring and not pink and not thumb:
            return 'H'

        # ── No fingers up ─────────────────────────
        if ext == 0:
            xs = [p.x for p in lm]; ys = [p.y for p in lm]
            w = max(xs) - min(xs);  h = max(ys) - min(ys)
            aspect = w / h if h > 0 else 1.0

            if aspect > 0.85 and not thumb:
                return 'O'
            if thumb:
                return 'A'

            # Check how many fingers fold over thumb
            over = sum(lm[t].y > lm[4].y for t in [8, 12, 16])
            if over >= 3:
                return 'M'
            if over == 2:
                return 'N'
            if over == 1:
                return 'T'
            return 'S'

        # ── Partially open / curved ───────────────
        xs = [p.x for p in lm]; ys = [p.y for p in lm]
        aspect = (max(xs)-min(xs)) / max(max(ys)-min(ys), 1e-5)
        if aspect > 0.65:
            return 'C'

        return 'E'   # hooked fingers fallback


# ──────────────────────────────────────────────────────────
# Module-level singleton (imported by uni.py)
# ──────────────────────────────────────────────────────────
_predictor: ASLPredictor | None = None


def _get_predictor() -> ASLPredictor:
    global _predictor
    if _predictor is None:
        _predictor = ASLPredictor()
    return _predictor


def predict_letter(frame: np.ndarray):
    """
    Convenience function used by uni.py.

    Returns:
        (letter, confidence)
    """
    return _get_predictor().predict(frame)
