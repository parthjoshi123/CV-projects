import collections
import math
import time

import cv2
import mediapipe as mp
import numpy as np

FONT, AA = cv2.FONT_HERSHEY_SIMPLEX, cv2.LINE_AA
CYAN, WHITE, GREEN = (0, 230, 255), (220, 220, 220), (0, 255, 140)
HAND_CONNECTIONS = [(0,1),(1,2),(2,3),(3,4), (0,5),(5,6),(6,7),(7,8), (5,9),(9,10),(10,11),(11,12),
                    (9,13),(13,14),(14,15),(15,16), (13,17),(17,18),(18,19),(19,20), (0,17)]


def put(img, text, pos, scale, color, thick=1, font=FONT):
    cv2.putText(img, text, pos, font, scale, color, thick, AA)


def text_width(text, scale, thick=1):
    return cv2.getTextSize(text, FONT, scale, thick)[0][0]


class BackgroundModel:
    def __init__(self):
        self.buf, self.bg, self.tick = collections.deque(maxlen=90), None, 0

    def update(self, frame):
        self.buf.append(frame.astype(np.float32))
        self.tick += 1
        if len(self.buf) >= 15 and self.tick % 6 == 0:
            self.bg = np.mean(self.buf, axis=0).astype(np.float32)
        return self.bg


class Segmenter:
    def __init__(self):
        self.seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        self.prev, self.idx = None, 0

    def get_mask(self, frame):
        h, w = frame.shape[:2]
        self.idx += 1
        if self.idx % 2 == 0 and self.prev is not None:
            return self.prev
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        raw = self.seg.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).segmentation_mask
        if raw is None:
            return self.prev if self.prev is not None else np.zeros((h, w), np.float32)
        mask = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        if self.prev is not None:
            mask = 0.6 * mask + 0.4 * self.prev
        hard, kernel = (mask > 0.25).astype(np.uint8) * 255, np.ones((15, 15), np.uint8)
        hard = cv2.dilate(cv2.morphologyEx(hard, cv2.MORPH_CLOSE, kernel), kernel)
        blurred = cv2.GaussianBlur(hard.astype(np.float32) / 255.0, (9, 9), 0)
        self.prev = np.clip(blurred * 1.3, 0, 1).astype(np.float32)
        return self.prev


def track_hands(hands, frame):
    """Return (pixel points of each hand, whether any hand is pinching)."""
    h, w = frame.shape[:2]
    sw = min(w, 480)
    small = cv2.resize(frame, (sw, int(h * sw / w)), interpolation=cv2.INTER_AREA)
    found = hands.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).multi_hand_landmarks or []
    points, pinch = [], False
    for lm in (f.landmark for f in found):
        points.append([(int(p.x * w), int(p.y * h)) for p in lm])
        palm = math.hypot(lm[0].x - lm[9].x, lm[0].y - lm[9].y)
        gap = math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)
        pinch |= palm > 1e-6 and gap / palm < 0.45
    return points, pinch


class Portal:
    def __init__(self):
        self.box, self.invisible = None, False
        self.alpha, self.scan, self.cooldown = 0.0, 0, 0

    def update(self, points, pinch):
        self.box = None
        if len(points) >= 2:
            (ax, ay), (bx, by) = points[0][8], points[1][8]
            if abs(ax - bx) > 80 and abs(ay - by) > 80:
                self.box = min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)
        self.cooldown = max(0, self.cooldown - 1)
        if pinch and self.cooldown == 0:
            self.invisible, self.cooldown = not self.invisible, 20
        step = 0.10 if self.alpha < self.invisible else -0.10
        limit = min if step > 0 else max
        self.alpha = limit(float(self.invisible), self.alpha + step)

    def render(self, frame, mask, bg, points):
        h, alpha = frame.shape[0], self.alpha
        if alpha > 0.01 and bg is not None:
            m = (mask if alpha < 0.97 else np.minimum(mask * 1.6, 1.0))[:, :, None] * alpha
            frame[:] = np.clip(frame.astype(np.float32) * (1 - m) + bg * m, 0, 255).astype(np.uint8)
            if alpha > 0.05:  # scanlines
                rows = (np.arange(0, h, 6) + self.scan) % h
                t, sm = 0.10 * alpha, mask[rows][:, :, None]
                color = np.array([0, 160, 220], np.float32)
                frame[rows] = (frame[rows].astype(np.float32) * (1 - t * sm) + color * t * sm).astype(np.uint8)
        for pts in points:  # hand mesh
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (255, 255, 255), 1, AA)
            for i, p in enumerate(pts):
                r = 6 if i in (4, 8) else 3
                cv2.circle(frame, p, r, (0, 0, 220), -1, AA)
                cv2.circle(frame, p, r, (255, 255, 255), 1, AA)
        if self.box:
            self.draw_box(frame)
        self.scan = (self.scan + 3) % h

    def draw_box(self, frame):
        x1, y1, x2, y2 = self.box
        a = max(0.4, 1.0 - self.alpha * 0.5)
        def glow(g):
            return (0, int(g * a), int(255 * a))
        for thick, strength, color in [(11, 0.12, glow(180)), (6, 0.30, glow(210)),
                                       (2, 0.70, glow(230)), (1, 1.00, (255, 255, 255))]:
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thick)
            cv2.addWeighted(overlay, strength * a, frame, 1 - strength * a, 0, frame)
        n = max(25, min(50, (x2 - x1) // 5, (y2 - y1) // 5))
        for x, y, dx, dy in [(x1, y1, n, n), (x2, y1, -n, n), (x1, y2, n, -n), (x2, y2, -n, -n)]:
            cv2.line(frame, (x, y), (x + dx, y), glow(240), 3, AA)
            cv2.line(frame, (x, y), (x, y + dy), glow(240), 3, AA)
        msg = "PINCH AGAIN  ->  REAPPEAR" if self.invisible else "PINCH THUMB + INDEX  ->  VANISH"
        x, y = (x1 + x2) // 2 - text_width(msg, 0.50) // 2, (y1 + y2) // 2
        put(frame, msg, (x + 1, y + 1), 0.50, (0, 0, 0), 2)
        put(frame, msg, (x, y), 0.50, glow(230))


def draw_hud(frame, portal, hand_count, pinch, fps):
    h, w = frame.shape[:2]
    alpha = portal.alpha
    for band in (frame[:48], frame[h - 46:]):  # dark top and bottom bars
        band[:] = (band * 0.35).astype(np.uint8)
    put(frame, "Ghost / Invisibility Mode  by Tuba", (16, 30), 0.60, CYAN)
    put(frame, f"FPS {fps:05.1f}", (w - 160, 30), 0.52, GREEN)
    put(frame, "[ MediaPipe + OpenCV ]", (w - 310, 30), 0.42, WHITE)
    if alpha > 0.05:
        pulse = int(abs(np.sin(time.time() * 5)) * 80 + 175)
        cv2.circle(frame, (w - 20, 12), 7, (0, pulse, 255), -1)
        put(frame, "GHOST ACTIVE", (w - 185, 16), 0.38, CYAN)
    elif portal.box:
        cv2.circle(frame, (w - 20, 12), 7, (0, 255, 80), -1)
        put(frame, "PORTAL READY  — PINCH TO VANISH", (w - 340, 16), 0.38, (0, 255, 80))

    y = h - 28
    cv2.rectangle(frame, (16, y), (176, y + 10), (40, 40, 40), -1)
    if int(160 * alpha) > 0:
        cv2.rectangle(frame, (16, y), (16 + int(160 * alpha), y + 10),
                      (int(80 * (1 - alpha)), int(200 * alpha), 255), -1)
    put(frame, f"GHOST {int(alpha * 100):3d}%", (16, y - 4), 0.40, CYAN)
    put(frame, f"HANDS  {hand_count}", (216, y + 8), 0.40, WHITE)
    put(frame, time.strftime("%H:%M:%S"), (w - 110, y + 8), 0.42, (80, 80, 80), font=cv2.FONT_HERSHEY_DUPLEX)

    if pinch:
        msg = "PINCH DETECTED!"
        put(frame, msg, ((w - text_width(msg, 0.55, 2)) // 2, h - 52), 0.55, (0, 255, 120), 2)
    elif alpha < 0.3 and not portal.box:
        msg = ("PINCH THUMB + INDEX TOGETHER ON EITHER HAND" if hand_count else
               "SHOW BOTH HANDS  ->  SPREAD APART  ->  PINCH TO VANISH")
        put(frame, msg, ((w - text_width(msg, 0.40)) // 2, h - 52), 0.40, (120, 120, 120))


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.read()[0]:
        print("Unable to read first frame.")
        return

    print("Initializing...")
    background, segmenter, portal = BackgroundModel(), Segmenter(), Portal()
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                     min_detection_confidence=0.5, min_tracking_confidence=0.4)
    fps_buf, last = collections.deque(maxlen=30), time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        bg = background.update(frame)
        mask = segmenter.get_mask(frame)
        points, pinch = track_hands(hands, frame)
        portal.update(points, pinch)
        portal.render(frame, mask, bg, points)

        now = time.time()
        fps_buf.append(1.0 / max(now - last, 1e-6))
        last = now
        draw_hud(frame, portal, len(points), pinch, np.mean(fps_buf))
        if bg is None:
            put(frame, "Building background... Please stay out of view", (20, 60), 0.8, (0, 255, 255), 2)

        cv2.imshow("Ghost / Invisibility Mode", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break
        if key == ord('r'):
            print("Resetting background model...")
            background = BackgroundModel()
        elif key == ord('c'):
            portal.invisible, portal.alpha = False, 0.0

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
