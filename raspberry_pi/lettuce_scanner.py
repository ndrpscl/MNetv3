import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from gpiozero import Button
from picamera2 import Picamera2
from RPLCD.i2c import CharLCD

MODEL_PATH = Path(_file_).resolve().parent.parent / "models" / "zenithV2.tflite"
CLASS_NAMES = ["Butterhead", "Crisphead", "Looseleaf", "Oak", "Others", "RedLeaf", "Romaine"]
IMAGE_SIZE = (320, 320)

BUTTON_PIN = 17
LCD_I2C_EXPANDER = "PCF8574"
LCD_I2C_ADDRESS = 0x27

NUM_POLLS = 5
POLL_INTERVAL_S = 0.3
MAX_CAPTURE_ATTEMPTS = 8
RESULT_HOLD_S = 3

# Default crop fraction — tuned so a single leaf fills the frame the way
# training images did. Full sensor frame is too wide/zoomed-out.
DEFAULT_CROP_FRACTION = 0.35

# If the default crop returns "Others", retry at these scales before giving
# up. Wider crops (closer to 1.0) tried first, since the most common real
# failure is a large leaf (e.g. Romaine) not fitting at the default crop —
# tighter crops (smaller numbers) are tried last since they only help with
# the opposite problem (leaf too small in frame).
CROP_FRACTIONS_FALLBACK = [0.45, 0.55, 0.70, 0.25]
FALLBACK_NUM_POLLS = 3
FALLBACK_CONFIDENCE_FLOOR = 0.7  # stricter than default pass, since fallback is actively hunting for a non-Others match

# Minimum raw softmax score for a single frame's prediction to count as a
# real vote for a specific variant. Below this, the frame votes "Others"
# instead. This exists because the model is a closed-set classifier and
# will always output some prediction even for non-lettuce objects; this
# floor filters out low-certainty guesses (e.g. 50-60% calls on ambiguous
# objects). It will NOT catch cases where the model is confidently wrong
# (e.g. a different leaf species scoring 90%+ as a known variant) — that
# is a model-training limitation, not something a runtime threshold fixes.
RAW_CONFIDENCE_FLOOR = 0.65


def load_interpreter(model_path):
    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    return interpreter


def capture_frame_at_scale(picam2, crop_fraction):
    """Capture a frame and crop to a centered square region at the given scale."""
    frame = picam2.capture_array()
    h, w = frame.shape[:2]

    crop_h = int(h * crop_fraction)
    crop_w = int(w * crop_fraction)
    top = (h - crop_h) // 2
    left = (w - crop_w) // 2

    return frame[top:top + crop_h, left:left + crop_w]


def classify_frame(interpreter, frame_rgb):
    """Runs inference on a single frame. Returns (predicted_index, raw_softmax_score)."""
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    resized = cv2.resize(frame_rgb, IMAGE_SIZE)
    input_data = np.expand_dims(resized, axis=0).astype(np.float32)

    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]["index"])[0]
    idx = int(np.argmax(output))
    raw_score = float(output[idx])
    return idx, raw_score


def poll_and_vote(interpreter, picam2, crop_fraction=DEFAULT_CROP_FRACTION, num_polls=NUM_POLLS):
    """Captures multiple frames at a given crop scale, majority-votes the class,
    and returns (winning_index, average_raw_confidence_of_winner)."""
    others_index = CLASS_NAMES.index("Others")
    votes = []
    raw_scores = []
    attempts = 0

    while len(votes) < num_polls and attempts < MAX_CAPTURE_ATTEMPTS:
        attempts += 1
        try:
            frame = capture_frame_at_scale(picam2, crop_fraction)
            idx, raw_score = classify_frame(interpreter, frame)
            if raw_score < RAW_CONFIDENCE_FLOOR:
                idx = others_index
            votes.append(idx)
            raw_scores.append(raw_score)
        except Exception as exc:
            print(f"Capture/classify failed (attempt {attempts}): {exc}")
            continue
        time.sleep(POLL_INTERVAL_S)

    if len(votes) < num_polls:
        return None, 0.0

    winner, _ = Counter(votes).most_common(1)[0]
    winning_raw_scores = [s for v, s in zip(votes, raw_scores) if v == winner]
    avg_raw_confidence = sum(winning_raw_scores) / len(winning_raw_scores) if winning_raw_scores else 0.0
    return winner, avg_raw_confidence


def poll_and_vote_with_fallback(interpreter, picam2):
    """Runs the default scale first; if it lands on 'Others', retries at
    alternate crop scales before accepting that result."""
    winner, confidence = poll_and_vote(interpreter, picam2)

    if winner is None:
        return winner, confidence

    others_index = CLASS_NAMES.index("Others")
    if winner != others_index:
        return winner, confidence

    print("Default scale returned Others, trying alternate crop scales...")
    for scale in CROP_FRACTIONS_FALLBACK:
        alt_winner, alt_confidence = poll_and_vote(
            interpreter, picam2, crop_fraction=scale, num_polls=FALLBACK_NUM_POLLS
        )
        if alt_winner is None:
            continue
        print(f"  scale={scale}: {CLASS_NAMES[alt_winner]} ({alt_confidence * 100:.0f}%)")
        if alt_winner != others_index and alt_confidence >= FALLBACK_CONFIDENCE_FLOOR:
            return alt_winner, alt_confidence

    # Nothing cleared the bar at any scale — stay with the original result
    return winner, confidence


def show_idle(lcd):
    lcd.clear()
    lcd.write_string("Press button to")
    lcd.cursor_pos = (1, 0)
    lcd.write_string("scan lettuce")


def show_processing(lcd):
    lcd.clear()
    lcd.write_string("Processing...")


def show_result(lcd, class_index, confidence):
    lcd.clear()
    if class_index is None:
        lcd.write_string("Camera Error")
        return

    label = CLASS_NAMES[class_index]
    if label == "Others":
        lcd.write_string("No Lettuce")
        lcd.cursor_pos = (1, 0)
        lcd.write_string("Detected")
    else:
        lcd.write_string(label)
        lcd.cursor_pos = (1, 0)
        lcd.write_string(f"Confidence: {confidence * 100:.0f}%")


def main():
    try:
        interpreter = load_interpreter(MODEL_PATH)
    except Exception as exc:
        print(f"Failed to load model at {MODEL_PATH}: {exc}")
        return

    lcd = CharLCD(LCD_I2C_EXPANDER, LCD_I2C_ADDRESS, cols=16, rows=2)
    button = Button(BUTTON_PIN, bounce_time=0.1)

    picam2 = Picamera2()
    picam2.configure(picam2.create_still_configuration(main={"format": "RGB888"}))
    picam2.start()
    time.sleep(1)  # let auto-exposure settle

    try:
        show_idle(lcd)
        while True:
            button.wait_for_press()
            show_processing(lcd)

            class_index, confidence = poll_and_vote_with_fallback(interpreter, picam2)

            try:
                show_result(lcd, class_index, confidence)
            except Exception as exc:
                print(f"LCD write failed: {exc}")

            print(f"Result: {CLASS_NAMES[class_index] if class_index is not None else 'Error'} "
                  f"({confidence * 100:.1f}%)")

            time.sleep(RESULT_HOLD_S)
            show_idle(lcd)
    except KeyboardInterrupt:
        pass
    finally:
        picam2.stop()
        lcd.close(clear=True)


if _name_ == "_main_":
    main()