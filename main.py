import cv2
import mediapipe as mp
import numpy as np
import textwrap
import time

# Poem lines (one sentence per line, as in reference)
POEM_LINES = [
    "The sun arose.",
    "Golden light gleamed.",
    "Dew drops sparkled.",
    "Birds sang sweetly.",
    "Flowers bloomed wide.",
    "Gentle breezes blew.",
    "Clouds drifted slowly.",
    "Sky was vast.",
    "World felt new.",
    "Life was simple.",
    "Peace settled deep.",
    "Love filled hearts.",
    "Joy bubbled forth.",
    "Hope whispered soft.",
    "Dreams took flight.",
    "Creativity flowed free.",
    "Spirit soared high.",
    "Body felt strong.",
    "Mind was clear.",
    "Soul found rest.",
    "Time stood still.",
    "All was good.",
    "Day began."
]

# MediaPipe setup (compatible with mediapipe >=0.10.x)
try:
    from mediapipe.python.solutions import hands as mp_hands
except ImportError:
    import mediapipe as mp
    mp_hands = mp.solutions.hands

# Colors
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
DIM_BG = (30, 30, 30)
GLOW = (0, 255, 100)

# Font
FONT = cv2.FONT_HERSHEY_SIMPLEX

FONT_SCALE = 0.7  # Crisp, readable, matches reference
FONT_THICKNESS = 1
LINE_SPACING = 8
PADDING = 18

# Smoothing
SMOOTHING_FRAMES = 5

# --- Hand Detection ---
def detect_hands(image, hands, prev_points):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    points = []
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Index fingertip = landmark 8
            h, w, _ = image.shape
            x = int(hand_landmarks.landmark[8].x * w)
            y = int(hand_landmarks.landmark[8].y * h)
            points.append((x, y))
    # Smoothing
    if prev_points is not None and len(points) == len(prev_points):
        points = [(
            int((p[0] + prev[0] * (SMOOTHING_FRAMES - 1)) / SMOOTHING_FRAMES),
            int((p[1] + prev[1] * (SMOOTHING_FRAMES - 1)) / SMOOTHING_FRAMES)
        ) for p, prev in zip(points, prev_points)]
    return points

# --- Rectangle from two points ---
def get_rectangle(points, frame_shape):
    h, w, _ = frame_shape
    if len(points) == 2:
        x1, y1 = points[0]
        x2, y2 = points[1]
        x_min, x_max = max(min(x1, x2), PADDING), min(max(x1, x2), w - PADDING)
        y_min, y_max = max(min(y1, y2), PADDING), min(max(y1, y2), h - PADDING)
        return (x_min, y_min, x_max, y_max)
    # Default center box
    cx, cy = w // 2, h // 2
    box_w, box_h = 320, 120
    return (cx - box_w // 2, cy - box_h // 2, cx + box_w // 2, cy + box_h // 2)

# --- Sentence Layout ---

def fit_text_to_box(poem_lines, box_w, box_h):
    # Always show at least one sentence, reducing font size if needed
    available_w = box_w - 2 * PADDING
    available_h = box_h - 2 * PADDING
    font_scale = FONT_SCALE
    fitting_lines = [s for s in poem_lines if cv2.getTextSize(s, FONT, font_scale, FONT_THICKNESS)[0][0] <= available_w]
    # If nothing fits, reduce font size until at least one fits
    while not fitting_lines and font_scale > 0.18:
        font_scale -= 0.04
        fitting_lines = [s for s in poem_lines if cv2.getTextSize(s, FONT, font_scale, FONT_THICKNESS)[0][0] <= available_w]
    if not fitting_lines:
        # Fallback: forcibly truncate the first sentence to fit
        s = poem_lines[0]
        for i in range(len(s), 0, -1):
            if cv2.getTextSize(s[:i], FONT, font_scale, FONT_THICKNESS)[0][0] <= available_w:
                fitting_lines = [s[:i]]
                break
    line_h = int(font_scale * 22) + LINE_SPACING
    max_fit = min(len(fitting_lines), max(1, available_h // line_h))
    visible_lines = fitting_lines[:max_fit]
    return visible_lines, 1, len(visible_lines), font_scale

# --- Draw Text Box and HUD ---
def draw_text_box(frame, rect, lines, font_scale):
    x1, y1, x2, y2 = rect
    # Dim background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), DIM_BG, -1)
    alpha = 0.25
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    # Main rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), WHITE, 2)
    # Corner brackets
    l = 22
    t = 3
    # Top-left
    cv2.line(frame, (x1, y1), (x1 + l, y1), WHITE, t)
    cv2.line(frame, (x1, y1), (x1, y1 + l), WHITE, t)
    # Top-right
    cv2.line(frame, (x2, y1), (x2 - l, y1), WHITE, t)
    cv2.line(frame, (x2, y1), (x2, y1 + l), WHITE, t)
    # Bottom-left
    cv2.line(frame, (x1, y2), (x1 + l, y2), WHITE, t)
    cv2.line(frame, (x1, y2), (x1, y2 - l), WHITE, t)
    # Bottom-right
    cv2.line(frame, (x2, y2), (x2 - l, y2), WHITE, t)
    cv2.line(frame, (x2, y2), (x2, y2 - l), WHITE, t)
    # Draw text, left-aligned, top padding, anti-aliased
    line_h = int(font_scale * 22) + LINE_SPACING
    y = y1 + PADDING + int(line_h * 0.8)
    for line in lines:
        cv2.putText(frame, line, (x1 + PADDING, y), FONT, font_scale, WHITE, FONT_THICKNESS, cv2.LINE_AA)
        y += line_h

# --- Draw HUD Overlay ---
def draw_hud(frame, rect, points, words_per_line, num_lines):
    x1, y1, x2, y2 = rect
    # Fingertip markers
    for pt in points:
        cv2.circle(frame, pt, 12, GLOW, -1)
        cv2.circle(frame, pt, 18, (0, 255, 0, 30), 2)
    # Lines from fingers to corners
    if len(points) == 2:
        cv2.line(frame, points[0], (x1, y1), GLOW, 1)
        cv2.line(frame, points[0], (x2, y2), GLOW, 1)
        cv2.line(frame, points[1], (x1, y1), GLOW, 1)
        cv2.line(frame, points[1], (x2, y2), GLOW, 1)
    # Stats in bottom right
    stat_text1 = f"sentences: {num_lines}"
    h, w, _ = frame.shape
    (tw, th), _ = cv2.getTextSize(stat_text1, FONT, 0.7, 2)
    x_stats = w - tw - 24
    y_stats = h - 30
    cv2.putText(frame, stat_text1, (x_stats, y_stats), FONT, 0.7, GREEN, 2, cv2.LINE_AA)


# --- Main Loop ---
def main():
    cap = cv2.VideoCapture(0)
    prev_points = None
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            points = detect_hands(frame, hands, prev_points)
            prev_points = points if points else prev_points
            rect = get_rectangle(points, frame.shape)
            x1, y1, x2, y2 = rect
            box_w, box_h = x2 - x1, y2 - y1
            lines, sentences_per_line, num_lines, font_scale = fit_text_to_box(POEM_LINES, box_w, box_h)
            draw_text_box(frame, rect, lines, font_scale)
            draw_hud(frame, rect, points, sentences_per_line, num_lines)
            cv2.imshow("Gesture-Controlled Dynamic Text Layout HUD", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
