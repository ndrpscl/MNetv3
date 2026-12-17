"""Webcam capture for the 140-image comparison test set.
Saves 320x320 center-cropped images to pr/test/<Class>/.
Keys: SPACE capture | n/p next/prev class | [ ] shrink/grow crop | q quit
"""
import sys, time
from pathlib import Path
import cv2

CLASSES = ["Butterhead", "Crisphead", "Looseleaf", "Oak", "Others", "RedLeaf", "Romaine"]
TARGET = 20
OUT = Path(__file__).resolve().parent / "pr" / "test"
CAM = int(sys.argv[1]) if len(sys.argv) > 1 else 0
frac = 0.60  # crop side as a fraction of frame height; tune with [ ] so the leaf fills the box like the Pi sample

for c in CLASSES:
    (OUT / c).mkdir(parents=True, exist_ok=True)

def count(c):
    return len(list((OUT / c).glob("*.jpg")))

cap = cv2.VideoCapture(CAM, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    sys.exit(f"Cannot open camera {CAM}. Try: python capture_webcam.py 1")

idx, flash = 0, 0
while True:
    ok, frame = cap.read()
    if not ok:
        continue
    h, w = frame.shape[:2]
    side = int(h * frac)
    x0, y0 = (w - side) // 2, (h - side) // 2
    crop = frame[y0:y0 + side, x0:x0 + side]
    view = frame.copy()
    cv2.rectangle(view, (x0, y0), (x0 + side, y0 + side), (0, 255, 0), 2)
    cls = CLASSES[idx]
    msg = f"{cls}: {count(cls)}/{TARGET}   crop={frac:.2f}"
    cv2.putText(view, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    if time.time() < flash:
        cv2.putText(view, "SAVED", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
    cv2.imshow("webcam capture", view)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    elif k == ord("n"):
        idx = (idx + 1) % len(CLASSES)
    elif k == ord("p"):
        idx = (idx - 1) % len(CLASSES)
    elif k == ord("["):
        frac = max(0.2, frac - 0.05)
    elif k == ord("]"):
        frac = min(1.0, frac + 0.05)
    elif k == 32:
        img = cv2.resize(crop, (320, 320), interpolation=cv2.INTER_AREA)
        n = count(cls) + 1
        cv2.imwrite(str(OUT / cls / f"{cls}_{n:03d}.jpg"), img)  # BGR -> correct colors on disk
        flash = time.time() + 0.4
cap.release()
cv2.destroyAllWindows()
print({c: count(c) for c in CLASSES})
