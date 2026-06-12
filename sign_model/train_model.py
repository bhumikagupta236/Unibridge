"""
train_model.py  –  Generate synthetic ASL hand-landmark data and train
                   a Random Forest classifier for all 26 letters (A-Z).

Run:
    python sign_model/train_model.py

Output:
    sign_model/asl_model.pkl   (loaded automatically by predictor.py)
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
from pathlib import Path

SAVE_PATH = Path(__file__).parent / "asl_model.pkl"
SAMPLES_PER_LETTER = 600
NOISE_SCALE = 0.020

# ──────────────────────────────────────────────
# 1.  BASE HAND TEMPLATE  (right hand, palm-facing-camera, all open)
#     21 landmarks × (x, y, z) in MediaPipe-normalised coords
# ──────────────────────────────────────────────
BASE = np.array([
    # 0  WRIST
    [0.50, 0.85, 0.00],
    # 1-4  THUMB  (CMC → MCP → IP → TIP)  extended
    [0.40, 0.78, -0.02], [0.30, 0.71, -0.03],
    [0.21, 0.63, -0.02], [0.13, 0.56, -0.01],
    # 5-8  INDEX
    [0.57, 0.65, 0.00], [0.59, 0.52, 0.00],
    [0.60, 0.41, 0.00], [0.61, 0.31, 0.00],
    # 9-12  MIDDLE
    [0.50, 0.63, 0.00], [0.50, 0.48, 0.00],
    [0.50, 0.37, 0.00], [0.50, 0.27, 0.00],
    # 13-16  RING
    [0.43, 0.64, 0.00], [0.42, 0.51, 0.00],
    [0.41, 0.40, 0.00], [0.40, 0.30, 0.00],
    # 17-20  PINKY
    [0.36, 0.68, 0.00], [0.34, 0.58, 0.00],
    [0.33, 0.50, 0.00], [0.32, 0.43, 0.00],
], dtype=np.float32)

PALM_CENTER = np.array([0.50, 0.72, 0.00], dtype=np.float32)

# Finger joint index groups  [MCP, PIP, DIP, TIP]
FINGER_JOINTS = {
    'index':  [5,  6,  7,  8],
    'middle': [9,  10, 11, 12],
    'ring':   [13, 14, 15, 16],
    'pinky':  [17, 18, 19, 20],
}


def curl_finger(pose, joints, amount):
    """Curl a 4-joint finger by `amount` (0=straight, 1=fully curled)."""
    mcp, pip, dip, tip = joints
    pose = pose.copy()
    base_mcp = pose[mcp]
    for idx, frac in [(pip, 0.50), (dip, 0.60), (tip, 0.65)]:
        target = base_mcp + frac * (PALM_CENTER - base_mcp)
        pose[idx] = pose[idx] + amount * (target - pose[idx])
    return pose


def make_pose(thumb_curl=0.0, index_curl=0.0, middle_curl=0.0,
              ring_curl=0.0, pinky_curl=0.0,
              thumb_adduct=0.0, noise=NOISE_SCALE):
    """Generate one landmark sample for the given hand configuration."""
    p = BASE.copy()

    # Thumb adduction (tuck across palm)
    if thumb_adduct > 0:
        tuck = np.array([0.44, 0.70, -0.01], dtype=np.float32)
        p[4] += thumb_adduct * (tuck - p[4])
        p[3] += thumb_adduct * 0.5 * (tuck - p[3])

    # Thumb curl (joints 1-4)
    tuck_tip = np.array([0.44, 0.69, -0.01], dtype=np.float32)
    p[4] += thumb_curl * (tuck_tip - p[4])
    p[3] += thumb_curl * 0.4 * (tuck_tip - p[3])

    # Curl fingers
    p = curl_finger(p, FINGER_JOINTS['index'],  index_curl)
    p = curl_finger(p, FINGER_JOINTS['middle'], middle_curl)
    p = curl_finger(p, FINGER_JOINTS['ring'],   ring_curl)
    p = curl_finger(p, FINGER_JOINTS['pinky'],  pinky_curl)

    p += np.random.randn(*p.shape).astype(np.float32) * noise
    return p


def pose_to_features(p):
    """Convert 21×3 pose into a flat feature vector (~77 dims)."""
    feats = list(p.flatten())
    wrist = p[0]
    for tip in [4, 8, 12, 16, 20]:
        feats.append(float(np.linalg.norm(p[tip] - wrist)))
    for a, b in [(4, 8), (8, 12), (12, 16), (16, 20), (4, 12)]:
        feats.append(float(np.linalg.norm(p[a] - p[b])))
    feats.append(float(np.linalg.norm(p[4] - p[5])))   # thumb tip – index MCP
    return np.array(feats, dtype=np.float32)


# ──────────────────────────────────────────────
# 2.  PER-LETTER HAND CONFIGURATIONS
# ──────────────────────────────────────────────
CONFIGS = {
    # Closed-fist letters
    'A': dict(thumb_curl=0.0,  index_curl=0.9,  middle_curl=0.85, ring_curl=0.85, pinky_curl=0.9,  thumb_adduct=0.15),
    'E': dict(thumb_curl=0.5,  index_curl=0.75, middle_curl=0.75, ring_curl=0.75, pinky_curl=0.75, thumb_adduct=0.8),
    'M': dict(thumb_curl=0.1,  index_curl=0.92, middle_curl=0.88, ring_curl=0.85, pinky_curl=0.92, thumb_adduct=1.0),
    'N': dict(thumb_curl=0.1,  index_curl=0.90, middle_curl=0.87, ring_curl=0.92, pinky_curl=0.92, thumb_adduct=1.0),
    'S': dict(thumb_curl=0.05, index_curl=0.9,  middle_curl=0.9,  ring_curl=0.9,  pinky_curl=0.9,  thumb_adduct=0.95),
    'T': dict(thumb_curl=0.05, index_curl=0.85, middle_curl=0.92, ring_curl=0.92, pinky_curl=0.92, thumb_adduct=0.75),

    # Curved letters
    'C': dict(thumb_curl=0.35, index_curl=0.38, middle_curl=0.38, ring_curl=0.38, pinky_curl=0.38, thumb_adduct=0.0),
    'O': dict(thumb_curl=0.5,  index_curl=0.52, middle_curl=0.52, ring_curl=0.52, pinky_curl=0.52, thumb_adduct=0.3),

    # All fingers extended
    'B': dict(thumb_curl=0.2,  index_curl=0.0,  middle_curl=0.0,  ring_curl=0.0,  pinky_curl=0.0,  thumb_adduct=0.9),

    # Index only
    'D': dict(thumb_curl=0.0,  index_curl=0.0,  middle_curl=0.85, ring_curl=0.85, pinky_curl=0.85, thumb_adduct=0.6),
    'G': dict(thumb_curl=0.0,  index_curl=0.0,  middle_curl=0.9,  ring_curl=0.9,  pinky_curl=0.9,  thumb_adduct=0.0),
    'L': dict(thumb_curl=0.0,  index_curl=0.0,  middle_curl=0.9,  ring_curl=0.9,  pinky_curl=0.9,  thumb_adduct=0.0),
    'X': dict(thumb_curl=0.2,  index_curl=0.55, middle_curl=0.9,  ring_curl=0.9,  pinky_curl=0.9,  thumb_adduct=0.3),
    'Z': dict(thumb_curl=0.2,  index_curl=0.0,  middle_curl=0.9,  ring_curl=0.9,  pinky_curl=0.9,  thumb_adduct=0.15),

    # Two fingers
    'H': dict(thumb_curl=0.1,  index_curl=0.0,  middle_curl=0.0,  ring_curl=0.9,  pinky_curl=0.9,  thumb_adduct=0.1),
    'K': dict(thumb_curl=0.0,  index_curl=0.0,  middle_curl=0.0,  ring_curl=0.9,  pinky_curl=0.9,  thumb_adduct=0.05),
    'R': dict(thumb_curl=0.2,  index_curl=0.0,  middle_curl=0.0,  ring_curl=0.9,  pinky_curl=0.9,  thumb_adduct=0.3),
    'U': dict(thumb_curl=0.2,  index_curl=0.0,  middle_curl=0.0,  ring_curl=0.9,  pinky_curl=0.9,  thumb_adduct=0.35),
    'V': dict(thumb_curl=0.2,  index_curl=0.0,  middle_curl=0.0,  ring_curl=0.9,  pinky_curl=0.9,  thumb_adduct=0.1),

    # Three fingers
    'F': dict(thumb_curl=0.0,  index_curl=0.7,  middle_curl=0.0,  ring_curl=0.0,  pinky_curl=0.0,  thumb_adduct=0.5),
    'P': dict(thumb_curl=0.0,  index_curl=0.0,  middle_curl=0.0,  ring_curl=0.9,  pinky_curl=0.9,  thumb_adduct=0.05),
    'W': dict(thumb_curl=0.2,  index_curl=0.0,  middle_curl=0.0,  ring_curl=0.0,  pinky_curl=0.9,  thumb_adduct=0.2),

    # Pinky-based
    'I': dict(thumb_curl=0.3,  index_curl=0.9,  middle_curl=0.9,  ring_curl=0.9,  pinky_curl=0.0,  thumb_adduct=0.3),
    'J': dict(thumb_curl=0.3,  index_curl=0.9,  middle_curl=0.9,  ring_curl=0.9,  pinky_curl=0.0,  thumb_adduct=0.28),
    'Y': dict(thumb_curl=0.0,  index_curl=0.9,  middle_curl=0.9,  ring_curl=0.9,  pinky_curl=0.0,  thumb_adduct=0.0),

    # Misc
    'Q': dict(thumb_curl=0.0,  index_curl=0.0,  middle_curl=0.9,  ring_curl=0.9,  pinky_curl=0.9,  thumb_adduct=0.05),
}


def generate_dataset():
    X, y = [], []
    for letter, cfg in CONFIGS.items():
        for _ in range(SAMPLES_PER_LETTER):
            pose = make_pose(**cfg)
            X.append(pose_to_features(pose))
            y.append(letter)
    return np.array(X), np.array(y)


if __name__ == '__main__':
    print("=" * 55)
    print("  ASL A-Z Model Trainer  (synthetic landmarks)")
    print("=" * 55)

    print(f"\n[1/3] Generating {len(CONFIGS)} × {SAMPLES_PER_LETTER} = "
          f"{len(CONFIGS)*SAMPLES_PER_LETTER} samples …")
    X, y = generate_dataset()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    print(f"      Train: {len(X_tr)}   Test: {len(X_te)}")

    print("[2/3] Training Random Forest (200 trees) …")
    clf = RandomForestClassifier(n_estimators=200, max_depth=None,
                                  random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)

    acc = accuracy_score(y_te, clf.predict(X_te))
    print(f"[3/3] Validation accuracy: {acc:.1%}\n")
    print(classification_report(y_te, clf.predict(X_te), zero_division=0))

    joblib.dump(clf, SAVE_PATH)
    print(f"\n✅  Model saved → {SAVE_PATH}")
    print("    Run uni.py to start the app with A-Z recognition.")
