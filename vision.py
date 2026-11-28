"""Temporal mark and ping detection for a captured Dota minimap region."""

from dataclasses import dataclass
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class MarkCandidate:
    x: int
    y: int
    width: int
    height: int
    pixels: int
    mask: np.ndarray
    color_bgr: tuple[int, int, int]


@dataclass(frozen=True)
class PingEvent:
    x: float
    y: float
    color_bgr: tuple[int, int, int]
    kind: str = "\u043e\u0431\u044b\u0447\u043d\u044b\u0439 \u0441\u0438\u0433\u043d\u0430\u043b"


def color_name(color_bgr: tuple[int, int, int]) -> str:
    pixel = np.uint8([[color_bgr]])
    hue, sat, value = (int(v) for v in cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0])
    if sat < 55 or value < 50:
        return "\u043d\u0435\u0439\u0442\u0440\u0430\u043b\u044c\u043d\u044b\u0439"
    if hue < 8 or hue >= 170:
        return "\u043a\u0440\u0430\u0441\u043d\u044b\u0439"
    if hue < 18:
        return "\u043e\u0440\u0430\u043d\u0436\u0435\u0432\u044b\u0439"
    if hue < 34:
        return "\u0436\u0451\u043b\u0442\u044b\u0439"
    if hue < 78:
        return "\u0437\u0435\u043b\u0451\u043d\u044b\u0439"
    if hue < 100:
        return "\u0433\u043e\u043b\u0443\u0431\u043e\u0439"
    if hue < 135:
        return "\u0441\u0438\u043d\u0438\u0439"
    if hue < 165:
        return "\u0444\u0438\u043e\u043b\u0435\u0442\u043e\u0432\u044b\u0439"
    return "\u0440\u043e\u0437\u043e\u0432\u044b\u0439"


def classify_map_location(x: float, y: float, width: int, height: int) -> str:
    """Coarse location label using the annotated minimap's normalized layout."""
    nx = min(1.0, max(0.0, x / max(1, width)))
    ny = min(1.0, max(0.0, y / max(1, height)))
    distance = lambda ax, ay: ((nx - ax) ** 2 + (ny - ay) ** 2) ** 0.5
    if min(distance(0.30, 0.37), distance(0.67, 0.63)) < 0.055:
        return "\u0420\u043e\u0448\u0430\u043d"
    # Radiant is the lower-left half of the minimap (screen y grows downward);
    # the old x+y split ran along the mid lane and swapped many jungle labels.
    radiant = ny > nx
    team = "\u0421\u0432\u0435\u0442\u0430" if radiant else "\u0422\u044c\u043c\u044b"
    if distance(0.12, 0.84) < 0.10:
        return "\u0431\u0430\u0437\u0430 \u0421\u0432\u0435\u0442\u0430"
    if distance(0.87, 0.14) < 0.10:
        return "\u0431\u0430\u0437\u0430 \u0422\u044c\u043c\u044b"
    if min(distance(0.31, 0.65), distance(0.69, 0.35)) < 0.075:
        return f"\u0442\u0440\u0435\u0443\u0433\u043e\u043b\u044c\u043d\u0438\u043a {team}"
    ax, ay, bx, by = 0.14, 0.83, 0.84, 0.16
    vx, vy = bx - ax, by - ay
    projection = min(1.0, max(0.0, ((nx - ax) * vx + (ny - ay) * vy) / (vx * vx + vy * vy)))
    mid_x, mid_y = ax + projection * vx, ay + projection * vy
    mid_distance = ((nx - mid_x) ** 2 + (ny - mid_y) ** 2) ** 0.5
    if mid_distance < 0.055:
        return "\u043c\u0438\u0434"
    if mid_distance < 0.13:
        return "\u0440\u0435\u043a\u0430"
    if (nx < 0.62 and ny < 0.23) or (nx > 0.38 and ny > 0.77):
        return "\u043b\u0451\u0433\u043a\u0430\u044f \u043b\u0438\u043d\u0438\u044f"
    if (nx > 0.76 and 0.30 < ny < 0.74) or (nx < 0.24 and 0.30 < ny < 0.68):
        return "\u0441\u043b\u043e\u0436\u043d\u0430\u044f \u043b\u0438\u043d\u0438\u044f"
    return f"\u043b\u0435\u0441 {team}"


def classify_ping_kind(frame_bgr: np.ndarray, cx: float, cy: float, radius: float) -> str:
    """Best-effort signal-wheel label from the icon inside a settled ping ring."""
    pad = max(9, int(radius * 0.72))
    x, y = int(cx), int(cy)
    crop = frame_bgr[max(0, y-pad):min(frame_bgr.shape[0], y+pad+1),
                     max(0, x-pad):min(frame_bgr.shape[1], x+pad+1)]
    ordinary = "\u043e\u0431\u044b\u0447\u043d\u044b\u0439 \u0441\u0438\u0433\u043d\u0430\u043b"
    if crop.size == 0:
        return ordinary
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    saturated = (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 75)
    hues = hsv[:, :, 0][saturated]
    non_blue = hues[(hues < 95) | (hues > 138)] if len(hues) else hues
    if len(non_blue):
        hue = int(np.median(non_blue))
        if 35 <= hue <= 88:
            return "\u0441\u043e\u044e\u0437\u043d\u044b\u0439 \u0432\u0430\u0440\u0434" if aspect_is_eye(saturated) else "\u043d\u0443\u0436\u043d\u0430 \u043f\u043e\u043c\u043e\u0449\u044c"
        if hue <= 12 or hue >= 170:
            return "\u0432\u0440\u0430\u0436\u0435\u0441\u043a\u0438\u0439 \u0432\u0430\u0440\u0434" if aspect_is_eye(saturated) else "\u0441\u0435\u0440\u0434\u0446\u0435 / \u0432\u043d\u0438\u043c\u0430\u043d\u0438\u0435"
        if 12 < hue < 35:
            return "\u0430\u0442\u0430\u043a\u0443\u0435\u043c" if has_cross(crop) else "\u043e\u0441\u0442\u043e\u0440\u043e\u0436\u043d\u043e"
    if has_cross(crop):
        return "\u0432\u043d\u0438\u043c\u0430\u043d\u0438\u0435 / \u043e\u0442\u043c\u0435\u043d\u0430"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    contours, _ = cv2.findContours(cv2.Canny(gray, 70, 150), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) < 18:
            continue
        approx = cv2.approxPolyDP(contour, 0.06 * cv2.arcLength(contour, True), True)
        if len(approx) == 3:
            return "\u043e\u0441\u0442\u043e\u0440\u043e\u0436\u043d\u043e"
    return ordinary


def aspect_is_eye(mask: np.ndarray) -> bool:
    points = cv2.findNonZero(mask.astype(np.uint8))
    if points is None:
        return False
    _, _, w, h = cv2.boundingRect(points)
    return max(w, h) / max(1, min(w, h)) > 1.35


def has_cross(image: np.ndarray) -> bool:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 75, 155)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=8,
                            minLineLength=max(5, min(image.shape[:2]) // 3), maxLineGap=4)
    if lines is None:
        return False
    slopes = []
    # OpenCV builds return either (N, 1, 4) or (N, 4); normalize both.
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = int(x2-x1), int(y2-y1)
        if abs(dx) >= 3:
            slopes.append(dy / dx)
    return any(a * b < -0.12 for i, a in enumerate(slopes) for b in slopes[i+1:])


class MarkDetector:
    """Find sparse, stable new strokes and group nearby letters into a word."""

    def __init__(self, stable_frames: int = 4, diff_threshold: int = 40) -> None:
        self.stable_frames = stable_frames
        self.diff_threshold = diff_threshold
        self.background: np.ndarray | None = None
        self.age: np.ndarray | None = None
        self.previous_frame: np.ndarray | None = None
        self.camera_exclusion_age: np.ndarray | None = None

    def reset(self) -> None:
        self.background = None
        self.age = None
        self.previous_frame = None
        self.camera_exclusion_age = None

    def commit(self, frame_bgr: np.ndarray) -> None:
        """Treat the settled drawing as the new baseline so later strokes are fresh events."""
        self.background = frame_bgr.astype(np.float32)
        self.age = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        self.previous_frame = frame_bgr.copy()
        self.camera_exclusion_age = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)

    def update(self, frame_bgr: np.ndarray, ignore_mask: np.ndarray | None = None) -> MarkCandidate | None:
        if self.background is None or self.age is None or self.age.shape != frame_bgr.shape[:2]:
            self.background = frame_bgr.astype(np.float32)
            self.age = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
            self.previous_frame = frame_bgr.copy()
            self.camera_exclusion_age = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
            return None

        background_u8 = cv2.convertScaleAbs(self.background)
        delta = cv2.absdiff(frame_bgr, background_u8)
        novelty = np.max(delta, axis=2) > self.diff_threshold
        if ignore_mask is not None and ignore_mask.shape == frame_bgr.shape[:2]:
            ignored = ignore_mask > 0
            self.background[ignored] = frame_bgr[ignored]
            self.age[ignored] = 0
            novelty &= ~ignored
        current_hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        camera_view = (current_hsv[:, :, 0] >= 78) & (current_hsv[:, :, 0] <= 105) & (current_hsv[:, :, 1] > 75) & (current_hsv[:, :, 2] > 90)
        camera_motion = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        if self.previous_frame is not None and self.previous_frame.shape == frame_bgr.shape:
            previous_hsv = cv2.cvtColor(self.previous_frame, cv2.COLOR_BGR2HSV)
            camera_view |= (previous_hsv[:, :, 0] >= 78) & (previous_hsv[:, :, 0] <= 105) & (previous_hsv[:, :, 1] > 75) & (previous_hsv[:, :, 2] > 90)
            frame_delta = cv2.absdiff(frame_bgr, self.previous_frame)
            changed = np.max(frame_delta, axis=2) > 14
            tint_now = (current_hsv[:, :, 0] >= 88) & (current_hsv[:, :, 0] <= 116) & (current_hsv[:, :, 1] > 35) & (current_hsv[:, :, 2] > 25)
            tint_prev = (previous_hsv[:, :, 0] >= 88) & (previous_hsv[:, :, 0] <= 116) & (previous_hsv[:, :, 1] > 35) & (previous_hsv[:, :, 2] > 25)
            moving_tint = (tint_now | tint_prev) & changed
            moving_tint = cv2.morphologyEx(moving_tint.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(moving_tint, connectivity=8)
            for index in range(1, count):
                x, y, w, h, area = (int(v) for v in stats[index])
                if w < frame_bgr.shape[1] * 0.06 or h < frame_bgr.shape[0] * 0.04:
                    continue
                if w > frame_bgr.shape[1] * 0.25 or h > frame_bgr.shape[0] * 0.25:
                    continue
                aspect = max(w, h) / max(1, min(w, h))
                density = area / max(1, w * h)
                if not 0.85 <= aspect <= 2.8 or density < 0.30:
                    continue
                component = labels[y:y+h, x:x+w] == index
                pixels = component & tint_now[y:y+h, x:x+w]
                if not np.any(pixels):
                    pixels = component & tint_prev[y:y+h, x:x+w]
                if not np.any(pixels):
                    continue
                color = current_hsv[y:y+h, x:x+w][pixels] if np.any(component & tint_now[y:y+h, x:x+w]) else previous_hsv[y:y+h, x:x+w][pixels]
                hue = float(np.median(color[:, 0]))
                if not 88 <= hue <= 116:
                    continue
                points = cv2.findNonZero(component.astype(np.uint8))
                hull = cv2.convexHull(points)
                cv2.fillConvexPoly(camera_motion[y:y+h, x:x+w], hull, 255)
        if self.camera_exclusion_age is None or self.camera_exclusion_age.shape != frame_bgr.shape[:2]:
            self.camera_exclusion_age = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        self.camera_exclusion_age = np.maximum(self.camera_exclusion_age.astype(np.int16) - 1, 0).astype(np.uint8)
        camera_motion = cv2.dilate(camera_motion, np.ones((5, 5), np.uint8), iterations=1)
        self.camera_exclusion_age[camera_motion > 0] = 18
        camera_view = cv2.dilate(camera_view.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        novelty &= ~camera_view & ~(self.camera_exclusion_age > 0)
        self.previous_frame = frame_bgr.copy()
        young = novelty & (self.age < self.stable_frames)
        stable = novelty & ~young
        self.age[novelty] = np.minimum(self.age[novelty].astype(np.uint16) + 1, 255).astype(np.uint8)
        self.age[~novelty] = 0
        self.background[~novelty] = self.background[~novelty] * 0.98 + frame_bgr[~novelty] * 0.02
        self.background[young] = self.background[young] * 0.98 + frame_bgr[young] * 0.02

        raw_mask = stable.astype(np.uint8) * 255
        raw_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        # Join adjacent mouse-written characters without merging the whole map.
        join_width = max(11, min(31, frame_bgr.shape[1] // 12))
        join_height = max(5, min(11, frame_bgr.shape[0] // 30))
        grouped = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, np.ones((join_height, join_width), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
        min_pixels = max(24, int(frame_bgr.shape[0] * frame_bgr.shape[1] * 0.00015))
        candidates: list[MarkCandidate] = []
        for index in range(1, count):
            x, y, width, height, pixels = (int(v) for v in stats[index])
            if pixels < min_pixels or max(width, height) < 20:
                continue
            extent = pixels / max(1, width * height)
            grouped_component = labels[y:y + height, x:x + width] == index
            # Keep the original stroke pixels for OCR; only use the closed mask to group nearby parts.
            group_mask = ((raw_mask[y:y + height, x:x + width] > 0) & grouped_component).astype(np.uint8) * 255
            stroke_density = cv2.countNonZero(group_mask) / max(1, width * height)
            if max(width, height) < 32 and stroke_density > 0.38:
                continue
            source_pixels = frame_bgr[y:y + height, x:x + width]
            color_mask = grouped_component & (raw_mask[y:y + height, x:x + width] > 0)
            if np.any(color_mask):
                hsv = cv2.cvtColor(source_pixels, cv2.COLOR_BGR2HSV)
                color_mask &= (hsv[:, :, 1] > 65) & (hsv[:, :, 2] > 45)
            color_pixels = source_pixels[color_mask]
            if not len(color_pixels):
                color_pixels = source_pixels[grouped_component]
            if not len(color_pixels):
                continue
            color = tuple(int(v) for v in np.median(color_pixels, axis=0))
            color_hsv = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_BGR2HSV)[0, 0]
            hue, saturation, brightness = (int(v) for v in color_hsv)
            aspect = max(width, height) / max(1, min(width, height))
            density = pixels / max(1, width * height)
            map_sized = width >= frame_bgr.shape[1] * 0.08 and height >= frame_bgr.shape[0] * 0.045
            # The Dota camera viewport is a translucent, cyan trapezoid. Its changed
            # pixels form a dense, wide component; mouse strokes remain thin/sparse.
            if 88 <= hue <= 112 and saturation >= 40 and brightness >= 30 and map_sized and 1.25 <= aspect <= 3.5 and density >= 0.16:
                continue
            candidates.append(MarkCandidate(x, y, width, height, pixels, group_mask, color))
        if not candidates:
            return None

        # A handwritten message is often made of many disconnected letters and
        # several lines. OCR needs one canvas containing the complete burst,
        # not just its largest connected stroke (usually one big letter).
        x0 = min(item.x for item in candidates)
        y0 = min(item.y for item in candidates)
        x1 = max(item.x + item.width for item in candidates)
        y1 = max(item.y + item.height for item in candidates)
        # Preserve detached diacritics (й/ё) and short strokes above or below a word.
        pad_x = max(6, frame_bgr.shape[1] // 40)
        pad_y = max(12, frame_bgr.shape[0] // 18)
        x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        x1, y1 = min(frame_bgr.shape[1], x1 + pad_x), min(frame_bgr.shape[0], y1 + pad_y)
        message_mask = raw_mask[y0:y1, x0:x1].copy()
        pixels = int(cv2.countNonZero(message_mask))
        hsv = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        colored = (message_mask > 0) & (hsv[:, :, 1] > 65) & (hsv[:, :, 2] > 45)
        if not np.any(colored):
            colored = message_mask > 0
        color = tuple(int(v) for v in np.median(frame_bgr[y0:y1, x0:x1][colored], axis=0))
        return MarkCandidate(x0, y0, x1 - x0, y1 - y0, pixels, message_mask, color)


class PingDetector:
    """Track newly appearing colored, expanding ring-shaped map pings."""

    def __init__(self) -> None:
        self.previous: np.ndarray | None = None
        self.tracks: list[dict] = []
        self.ring_masks: list[dict] = []
        self.active_mask: np.ndarray | None = None

    def reset(self) -> None:
        self.previous = None
        self.tracks.clear()
        self.ring_masks.clear()
        self.active_mask = None

    def update(self, frame_bgr: np.ndarray, now: float | None = None) -> list[PingEvent]:
        now = time.monotonic() if now is None else now
        if self.previous is None or self.previous.shape != frame_bgr.shape:
            self.previous = frame_bgr.copy()
            self.active_mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
            return []
        self.active_mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)

        delta = cv2.absdiff(frame_bgr, self.previous)
        self.previous = frame_bgr.copy()
        changed = np.max(delta, axis=2) > 36
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        signal_color = (hsv[:, :, 1] > 85) & (hsv[:, :, 2] > 65)
        mask = (changed & signal_color).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        sightings: list[tuple[float, float, float, tuple[int, int, int]]] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 70 or area > 6000:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            if min(width, height) < 11 or max(width, height) / max(1, min(width, height)) > 1.55:
                continue
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-6)
            if circularity < 0.34:
                continue
            component = np.zeros(mask.shape, dtype=np.uint8)
            cv2.drawContours(component, [contour], -1, 255, -1)
            color_pixels = frame_bgr[(component > 0) & (mask > 0)]
            if not len(color_pixels):
                continue
            color = tuple(int(v) for v in np.median(color_pixels, axis=0))
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            sightings.append((cx, cy, radius, color))

        for cx, cy, radius, color in sightings:
            track = min(
                (t for t in self.tracks if now - t["last"] < 0.9),
                key=lambda t: (t["x"] - cx) ** 2 + (t["y"] - cy) ** 2,
                default=None,
            )
            matched = track is not None and (track["x"] - cx) ** 2 + (track["y"] - cy) ** 2 < 10 ** 2
            # A ping expands around one fixed point. A courier or hero icon moves;
            # don't merge those sightings into a growing ping track.
            if matched:
                track["x"] = track["x"] * 0.8 + cx * 0.2
                track["y"] = track["y"] * 0.8 + cy * 0.2
                track["last"] = now
                track["hits"] += 1
                track["min_r"] = min(track["min_r"], radius)
                track["max_r"] = max(track["max_r"], radius)
                track["color"] = color
                track["kind"] = classify_ping_kind(frame_bgr, cx, cy, radius)
            else:
                self.tracks.append({"x": cx, "y": cy, "first": now, "last": now, "hits": 1,
                                    "min_r": radius, "max_r": radius, "color": color,
                                    "kind": classify_ping_kind(frame_bgr, cx, cy, radius)})

            if matched and track["hits"] >= 3 and track["max_r"] - track["min_r"] >= 5.0:
                ring = min(
                    (r for r in self.ring_masks if now - r["last"] < 1.8),
                    key=lambda r: (r["x"] - track["x"]) ** 2 + (r["y"] - track["y"]) ** 2,
                    default=None,
                )
                if ring is not None and (ring["x"] - track["x"]) ** 2 + (ring["y"] - track["y"]) ** 2 < 10 ** 2:
                    ring.update(x=track["x"], y=track["y"], radius=track["max_r"], last=now)
                else:
                    self.ring_masks.append({"x": track["x"], "y": track["y"], "radius": track["max_r"], "last": now})

        completed: list[PingEvent] = []
        remaining = []
        for track in self.tracks:
            if now - track["last"] <= 0.75:
                remaining.append(track)
            elif track["hits"] >= 3 and track["max_r"] - track["min_r"] >= 5.0:
                completed.append(PingEvent(track["x"], track["y"], track["color"], track["kind"]))
        self.tracks = remaining
        self.ring_masks = [r for r in self.ring_masks if now - r["last"] <= 1.8]
        if self.active_mask is None or self.active_mask.shape != frame_bgr.shape[:2]:
            self.active_mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        for ring in self.ring_masks:
            cv2.circle(self.active_mask, (int(ring["x"]), int(ring["y"])), int(ring["radius"] + 8), 255, -1)
        return completed
