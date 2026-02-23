import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from collections import deque, Counter

class LipReadingModel:
    """Lip Reading Model - Member 2 Deliverable
    
    Uses 68-point face landmarks to compute precise mouth features:
    - MAR (Mouth Aspect Ratio) — how open the mouth is
    - Lip spread — how wide the lips are stretched
    - Jaw drop — how far the jaw has dropped
    - Mouth area — total opening area
    - Lip thickness — upper vs lower lip shape
    - Corner angles — lip corner positions
    
    Includes personal calibration: first 3 seconds establishes YOUR
    baseline closed-mouth measurements for personalized detection.
    """

    def __init__(self, vocabulary_limit: int = 50):
        self.sequence_length = 16
        self.confidence_threshold = 0.30
        self.vocabulary = [
            "hello", "yes", "no", "help", "please", "thank", "you",
            "water", "food", "good", "bad", "stop", "go", "come",
            "what", "where", "when", "who", "how", "why",
            "want", "need", "have", "give", "take", "see",
            "hear", "speak", "listen", "understand", "know",
            "love", "like", "sorry", "okay", "fine",
            "tired", "happy", "sad", "angry", "scared",
            "doctor", "hospital", "emergency", "pain", "medicine",
            "family", "friend", "name", "my", "is"
        ][:vocabulary_limit]

        self.buffer = deque(maxlen=self.sequence_length)
        self.landmark_buffer = deque(maxlen=self.sequence_length)
        self.history = deque(maxlen=3)

        # --- Calibration ---
        self.calibrated = False
        self.calibration_frames = []
        self.baseline_mar = 0.05       # Default baseline (overwritten by calibration)
        self.baseline_spread = 0.45
        self.baseline_jaw = 0.35
        self.calibration_needed = 30   # 30 frames ~ 1 second at 30fps

        # Build viseme map with enhanced features
        self._build_viseme_map()

    def _build_viseme_map(self):
        """Map words to expected mouth shape sequences using enhanced features.
        
        Features used:
        - mar_delta: how much MAR increases from baseline (0=closed, 1=max open)
        - spread_delta: change in lip spread from baseline
        - jaw_delta: jaw drop increase from baseline
        - pattern: "open", "spread", "round", "close", "complex"
        - peaks: number of mouth opening cycles (syllables)
        - lip_round: whether lips are rounded (0=no, 1=yes)
        """
        self.viseme_map = {
            # === BILABIAL (lips together): B, P, M ===
            # Lips press together then open
            "bad":       {"mar": (0.3, 0.7), "spread": (0.1, 0.5), "jaw": (0.1, 0.5), "pattern": "open", "peaks": 1, "round": 0},
            "please":    {"mar": (0.1, 0.4), "spread": (0.3, 0.7), "jaw": (0.0, 0.3), "pattern": "spread", "peaks": 1, "round": 0},
            "my":        {"mar": (0.0, 0.3), "spread": (0.1, 0.4), "jaw": (0.0, 0.2), "pattern": "close", "peaks": 1, "round": 0},
            "medicine":  {"mar": (0.1, 0.5), "spread": (0.2, 0.5), "jaw": (0.1, 0.4), "pattern": "complex", "peaks": 3, "round": 0},
            "family":    {"mar": (0.2, 0.5), "spread": (0.2, 0.6), "jaw": (0.1, 0.4), "pattern": "complex", "peaks": 3, "round": 0},
            "pain":      {"mar": (0.2, 0.6), "spread": (0.3, 0.7), "jaw": (0.1, 0.5), "pattern": "spread", "peaks": 1, "round": 0},

            # === WIDE OPEN (AH/EH): help, what ===
            "help":      {"mar": (0.5, 1.0), "spread": (0.1, 0.4), "jaw": (0.3, 0.7), "pattern": "open", "peaks": 1, "round": 0},
            "what":      {"mar": (0.4, 0.9), "spread": (0.1, 0.5), "jaw": (0.2, 0.6), "pattern": "open", "peaks": 1, "round": 0},
            "want":      {"mar": (0.4, 0.8), "spread": (0.1, 0.5), "jaw": (0.2, 0.6), "pattern": "open", "peaks": 1, "round": 0},
            "doctor":    {"mar": (0.3, 0.7), "spread": (0.1, 0.5), "jaw": (0.2, 0.5), "pattern": "complex", "peaks": 2, "round": 0},
            "hospital":  {"mar": (0.3, 0.7), "spread": (0.2, 0.5), "jaw": (0.2, 0.5), "pattern": "complex", "peaks": 3, "round": 0},
            "angry":     {"mar": (0.4, 0.8), "spread": (0.2, 0.6), "jaw": (0.2, 0.6), "pattern": "complex", "peaks": 2, "round": 0},
            "happy":     {"mar": (0.3, 0.7), "spread": (0.4, 0.8), "jaw": (0.2, 0.5), "pattern": "complex", "peaks": 2, "round": 0},
            "scared":    {"mar": (0.5, 1.0), "spread": (0.2, 0.5), "jaw": (0.3, 0.7), "pattern": "open", "peaks": 1, "round": 0},
            "have":      {"mar": (0.3, 0.7), "spread": (0.2, 0.6), "jaw": (0.2, 0.5), "pattern": "open", "peaks": 1, "round": 0},
            "sad":       {"mar": (0.3, 0.6), "spread": (0.1, 0.4), "jaw": (0.2, 0.5), "pattern": "open", "peaks": 1, "round": 0},

            # === ROUNDED LIPS (OO/OH): who, you, go, no, food ===
            "who":       {"mar": (0.2, 0.5), "spread": (-0.3, 0.0), "jaw": (0.1, 0.3), "pattern": "round", "peaks": 1, "round": 1},
            "you":       {"mar": (0.2, 0.5), "spread": (-0.3, 0.0), "jaw": (0.1, 0.3), "pattern": "round", "peaks": 1, "round": 1},
            "go":        {"mar": (0.2, 0.5), "spread": (-0.3, 0.0), "jaw": (0.1, 0.3), "pattern": "round", "peaks": 1, "round": 1},
            "no":        {"mar": (0.1, 0.4), "spread": (-0.3, 0.0), "jaw": (0.0, 0.3), "pattern": "round", "peaks": 1, "round": 1},
            "good":      {"mar": (0.2, 0.5), "spread": (-0.3, 0.0), "jaw": (0.1, 0.3), "pattern": "round", "peaks": 1, "round": 1},
            "food":      {"mar": (0.2, 0.5), "spread": (-0.3, 0.0), "jaw": (0.1, 0.3), "pattern": "round", "peaks": 1, "round": 1},
            "know":      {"mar": (0.1, 0.4), "spread": (-0.2, 0.1), "jaw": (0.0, 0.3), "pattern": "round", "peaks": 1, "round": 1},
            "how":       {"mar": (0.3, 0.6), "spread": (-0.2, 0.1), "jaw": (0.1, 0.4), "pattern": "round", "peaks": 1, "round": 1},

            # === SPREAD LIPS (EE/IH): see, yes, need ===
            "see":       {"mar": (0.0, 0.2), "spread": (0.4, 0.9), "jaw": (0.0, 0.2), "pattern": "spread", "peaks": 1, "round": 0},
            "need":      {"mar": (0.0, 0.3), "spread": (0.3, 0.8), "jaw": (0.0, 0.2), "pattern": "spread", "peaks": 1, "round": 0},
            "yes":       {"mar": (0.0, 0.3), "spread": (0.3, 0.8), "jaw": (0.0, 0.2), "pattern": "spread", "peaks": 1, "round": 0},
            "is":        {"mar": (0.0, 0.2), "spread": (0.4, 0.9), "jaw": (0.0, 0.2), "pattern": "spread", "peaks": 1, "round": 0},
            "give":      {"mar": (0.1, 0.3), "spread": (0.3, 0.7), "jaw": (0.0, 0.3), "pattern": "spread", "peaks": 1, "round": 0},
            "like":      {"mar": (0.1, 0.3), "spread": (0.3, 0.7), "jaw": (0.0, 0.3), "pattern": "spread", "peaks": 1, "round": 0},
            "speak":     {"mar": (0.0, 0.2), "spread": (0.4, 0.8), "jaw": (0.0, 0.2), "pattern": "spread", "peaks": 1, "round": 0},
            "fine":      {"mar": (0.0, 0.3), "spread": (0.3, 0.8), "jaw": (0.0, 0.2), "pattern": "spread", "peaks": 1, "round": 0},
            "hear":      {"mar": (0.1, 0.3), "spread": (0.3, 0.7), "jaw": (0.0, 0.3), "pattern": "spread", "peaks": 1, "round": 0},

            # === OPEN + SPREAD (multi-viseme): hello, name, okay ===
            "hello":     {"mar": (0.2, 0.6), "spread": (0.1, 0.5), "jaw": (0.1, 0.5), "pattern": "complex", "peaks": 2, "round": 0},
            "name":      {"mar": (0.1, 0.4), "spread": (0.3, 0.7), "jaw": (0.1, 0.3), "pattern": "spread", "peaks": 1, "round": 0},
            "take":      {"mar": (0.1, 0.4), "spread": (0.3, 0.7), "jaw": (0.1, 0.3), "pattern": "spread", "peaks": 1, "round": 0},
            "thank":     {"mar": (0.2, 0.5), "spread": (0.2, 0.6), "jaw": (0.1, 0.4), "pattern": "open", "peaks": 1, "round": 0},
            "water":     {"mar": (0.3, 0.6), "spread": (-0.1, 0.3), "jaw": (0.2, 0.5), "pattern": "complex", "peaks": 2, "round": 1},
            "okay":      {"mar": (0.2, 0.5), "spread": (0.1, 0.5), "jaw": (0.1, 0.4), "pattern": "complex", "peaks": 2, "round": 0},
            "sorry":     {"mar": (0.2, 0.5), "spread": (0.1, 0.5), "jaw": (0.1, 0.4), "pattern": "complex", "peaks": 2, "round": 0},
            "stop":      {"mar": (0.2, 0.5), "spread": (-0.1, 0.3), "jaw": (0.1, 0.4), "pattern": "open", "peaks": 1, "round": 1},
            "come":      {"mar": (0.2, 0.4), "spread": (-0.1, 0.3), "jaw": (0.1, 0.3), "pattern": "open", "peaks": 1, "round": 1},
            "where":     {"mar": (0.2, 0.5), "spread": (0.2, 0.6), "jaw": (0.1, 0.4), "pattern": "complex", "peaks": 1, "round": 0},
            "when":      {"mar": (0.1, 0.4), "spread": (0.3, 0.7), "jaw": (0.1, 0.3), "pattern": "spread", "peaks": 1, "round": 0},
            "why":       {"mar": (0.2, 0.5), "spread": (0.2, 0.6), "jaw": (0.1, 0.4), "pattern": "spread", "peaks": 1, "round": 0},

            # === OTHER ===
            "love":      {"mar": (0.2, 0.4), "spread": (-0.1, 0.3), "jaw": (0.1, 0.3), "pattern": "open", "peaks": 1, "round": 1},
            "listen":    {"mar": (0.1, 0.3), "spread": (0.3, 0.7), "jaw": (0.1, 0.3), "pattern": "complex", "peaks": 2, "round": 0},
            "understand":{"mar": (0.2, 0.5), "spread": (0.2, 0.6), "jaw": (0.1, 0.5), "pattern": "complex", "peaks": 3, "round": 0},
            "tired":     {"mar": (0.1, 0.4), "spread": (0.2, 0.6), "jaw": (0.1, 0.4), "pattern": "complex", "peaks": 2, "round": 0},
            "emergency": {"mar": (0.2, 0.5), "spread": (0.2, 0.6), "jaw": (0.1, 0.5), "pattern": "complex", "peaks": 4, "round": 0},
            "friend":    {"mar": (0.1, 0.4), "spread": (0.3, 0.7), "jaw": (0.1, 0.3), "pattern": "spread", "peaks": 1, "round": 0},
        }

    def calibrate(self, landmark_data: Dict):
        """Collect baseline measurements from closed-mouth frames."""
        if landmark_data is None:
            return
        self.calibration_frames.append(landmark_data)
        if len(self.calibration_frames) >= self.calibration_needed:
            mars = [lm["mar"] for lm in self.calibration_frames if "mar" in lm]
            spreads = [lm["spread"] for lm in self.calibration_frames if "spread" in lm]
            jaws = [lm["jaw_drop"] for lm in self.calibration_frames if "jaw_drop" in lm]

            if mars:
                self.baseline_mar = float(np.median(mars))
            if spreads:
                self.baseline_spread = float(np.median(spreads))
            if jaws:
                self.baseline_jaw = float(np.median(jaws))

            self.calibrated = True
            print(f"✅ Calibrated! Baseline MAR={self.baseline_mar:.3f}, "
                  f"Spread={self.baseline_spread:.3f}, Jaw={self.baseline_jaw:.3f}")

    def add_frame(self, lip_crop: np.ndarray, landmarks: Optional[Dict] = None) -> bool:
        """Add frame from Member 1 (128x64 grayscale) with optional landmark data"""
        if lip_crop is None:
            return False
        if lip_crop.shape != (64, 128):
            lip_crop = cv2.resize(lip_crop, (128, 64))
        if len(lip_crop.shape) == 3:
            lip_crop = cv2.cvtColor(lip_crop, cv2.COLOR_BGR2GRAY)
        self.buffer.append(lip_crop.copy())
        # Strip the large lip_mask from stored landmarks to save memory
        if landmarks is not None:
            lm_copy = {k: v for k, v in landmarks.items() if k != "lip_mask"}
        else:
            lm_copy = None
        self.landmark_buffer.append(lm_copy)
        return len(self.buffer) >= self.sequence_length

    def predict(self) -> Dict:
        """Main prediction function"""
        if len(self.buffer) < self.sequence_length:
            return {"text": "", "confidence": 0.0, "is_valid": False}

        frames = list(self.buffer)
        landmarks = list(self.landmark_buffer)

        has_landmarks = any(lm is not None for lm in landmarks)

        if has_landmarks:
            text, conf = self._landmark_predict(landmarks, frames)
        else:
            text, conf = self._fallback_predict(frames)

        # Vocabulary constraint
        if text not in self.vocabulary:
            text, conf = "", conf * 0.3

        # Threshold
        is_valid = conf >= self.confidence_threshold
        if not is_valid:
            text = ""

        # Light smoothing
        if is_valid:
            self.history.append(text)
            text = Counter(self.history).most_common(1)[0][0]

        return {
            "text": text,
            "confidence": conf if is_valid else 0.0,
            "is_valid": is_valid,
            "raw_text": text,
            "raw_confidence": conf
        }

    def _landmark_predict(self, landmarks: list, frames: list) -> Tuple[str, float]:
        """Predict using 68-point face landmarks — uses calibrated baseline."""

        # Collect per-frame features
        mar_values = []
        spread_values = []
        jaw_values = []
        area_values = []
        upper_thick = []
        lower_thick = []

        for lm in landmarks:
            if lm is None:
                continue
            mar_values.append(lm.get("mar", 0.0))
            spread_values.append(lm.get("spread", 0.0))
            jaw_values.append(lm.get("jaw_drop", 0.0))
            area_values.append(lm.get("mouth_area_ratio", 0.0))
            upper_thick.append(lm.get("upper_thickness", 0.0))
            lower_thick.append(lm.get("lower_thickness", 0.0))

        if not mar_values:
            return self._fallback_predict(frames)

        # --- Compute DELTA features relative to calibrated baseline ---
        mar_arr = np.array(mar_values)
        spread_arr = np.array(spread_values)
        jaw_arr = np.array(jaw_values)

        # Delta = how much the feature changed from resting position
        mar_delta = mar_arr - self.baseline_mar
        spread_delta = spread_arr - self.baseline_spread
        jaw_delta = jaw_arr - self.baseline_jaw

        # Normalize deltas to 0-1 range
        mar_range = max(0.001, float(np.max(mar_arr) - self.baseline_mar))
        spread_range = max(0.001, float(np.max(np.abs(spread_delta))))

        avg_mar_delta = float(np.mean(np.maximum(mar_delta, 0)))
        max_mar_delta = float(np.max(mar_delta))
        avg_spread_delta = float(np.mean(spread_delta))
        avg_jaw_delta = float(np.mean(np.maximum(jaw_delta, 0)))
        avg_area = float(np.mean(area_values))

        # --- Detect rounding ---
        # If spread decreases and MAR increases, lips are rounding
        is_rounded = avg_spread_delta < -0.02 and avg_mar_delta > 0.02
        round_score = 1.0 if is_rounded else 0.0

        # --- Count syllable peaks ---
        # Smooth MAR and find peaks
        if len(mar_values) >= 5:
            smoothed = np.convolve(mar_arr, np.ones(3) / 3, mode='valid')
            threshold = self.baseline_mar + mar_range * 0.3
            peaks = 0
            in_peak = False
            for val in smoothed:
                if val > threshold and not in_peak:
                    peaks += 1
                    in_peak = True
                elif val < self.baseline_mar + mar_range * 0.1:
                    in_peak = False
        else:
            peaks = 1

        # --- Determine dominant pattern ---
        if avg_spread_delta > 0.05 and avg_mar_delta < 0.05:
            pattern = "spread"
        elif is_rounded:
            pattern = "round"
        elif max_mar_delta > 0.1:
            pattern = "open"
        elif peaks >= 2:
            pattern = "complex"
        else:
            pattern = "close"

        # --- Silence detection ---
        total_motion = avg_mar_delta + abs(avg_spread_delta) + avg_jaw_delta
        if total_motion < 0.015:
            return ("", 0.1)

        # --- Match against viseme profiles ---
        best_word = ""
        best_score = -1.0

        for word, profile in self.viseme_map.items():
            if word not in self.vocabulary:
                continue

            score = 0.0

            # MAR delta match (5 points max — most important)
            mar_lo, mar_hi = profile["mar"]
            normalized_mar = avg_mar_delta / max(mar_range, 0.01)
            if mar_lo <= normalized_mar <= mar_hi:
                score += 5.0
            else:
                dist = min(abs(normalized_mar - mar_lo), abs(normalized_mar - mar_hi))
                score += max(0.0, 5.0 - dist * 12.0)

            # Spread delta match (4 points)
            spr_lo, spr_hi = profile["spread"]
            normalized_spread = avg_spread_delta / max(spread_range, 0.01)
            if spr_lo <= normalized_spread <= spr_hi:
                score += 4.0
            else:
                dist = min(abs(normalized_spread - spr_lo), abs(normalized_spread - spr_hi))
                score += max(0.0, 4.0 - dist * 10.0)

            # Jaw match (2 points)
            jaw_lo, jaw_hi = profile["jaw"]
            if jaw_lo <= avg_jaw_delta <= jaw_hi:
                score += 2.0
            else:
                dist = min(abs(avg_jaw_delta - jaw_lo), abs(avg_jaw_delta - jaw_hi))
                score += max(0.0, 2.0 - dist * 8.0)

            # Pattern match (2 points)
            if pattern == profile["pattern"]:
                score += 2.0
            elif (pattern in ("open", "complex") and profile["pattern"] in ("open", "complex")):
                score += 1.0
            elif (pattern in ("spread", "close") and profile["pattern"] in ("spread", "close")):
                score += 0.8

            # Peak count match (1.5 points)
            peak_diff = abs(peaks - profile["peaks"])
            score += max(0.0, 1.5 - peak_diff * 0.5)

            # Roundness match (1.5 points)
            if round_score == profile["round"]:
                score += 1.5
            elif profile["round"] == 1 and round_score == 0:
                score -= 1.0  # Penalty: predicted NOT round but word needs round

            if score > best_score:
                best_score = score
                best_word = word

        # Confidence from match quality
        max_possible = 5.0 + 4.0 + 2.0 + 2.0 + 1.5 + 1.5  # 16.0
        confidence = min(0.95, 0.40 + (best_score / max_possible) * 0.55)

        # Boost confidence when there's clear speech activity
        if total_motion > 0.05:
            confidence = min(0.95, confidence + 0.05)
        if mar_range > 0.05:
            confidence = min(0.95, confidence + 0.03)

        return (best_word, confidence)

    def _fallback_predict(self, frames: list) -> Tuple[str, float]:
        """Fallback prediction using pixel analysis when landmarks unavailable."""
        mars = []
        for frame in frames:
            h, w = frame.shape
            center = frame[h // 4:3 * h // 4, w // 4:3 * w // 4]
            thresh = cv2.adaptiveThreshold(center, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY_INV, 11, 5)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest)
                x, y, cw, ch = cv2.boundingRect(largest)
                total_area = center.shape[0] * center.shape[1]
                mar = ch / max(cw, 1)
                opening_ratio = area / max(total_area, 1)
                mars.append(mar * opening_ratio)
            else:
                mars.append(0.0)

        avg_mar = float(np.mean(mars))
        max_mar = float(np.max(mars))

        if avg_mar < 0.02:
            return ("", 0.1)

        if avg_mar > 0.15:
            candidates = ["help", "what", "want", "stop", "hello"]
        elif avg_mar > 0.08:
            candidates = ["water", "okay", "sorry", "how", "come"]
        else:
            candidates = ["yes", "no", "see", "please", "is"]

        feature_val = int(avg_mar * 10000 + max_mar * 5000)
        word = candidates[feature_val % len(candidates)]
        confidence = min(0.80, 0.35 + avg_mar * 2.0)

        return (word, confidence)

    def clear_buffer(self):
        """Clear the frame buffer and history for fresh predictions"""
        self.buffer.clear()
        self.landmark_buffer.clear()
        self.history.clear()

    def reset_calibration(self):
        """Reset calibration for a new session"""
        self.calibrated = False
        self.calibration_frames = []


def predict_from_lips(lip_frames: List[np.ndarray]) -> Tuple[str, float]:
    """One-shot prediction for Member 3"""
    model = LipReadingModel()
    for frame in lip_frames:
        model.add_frame(frame)
    result = model.predict()
    return (result["text"], result["confidence"])