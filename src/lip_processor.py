"""
Lip Processor for Silent Speaker
Member 1 - Using OpenCV FacemarkLBF for 68-point face landmarks
Enhanced with lip mask, jaw tracking, and vocabulary overlay
"""

import cv2
import numpy as np
import time
import os
import math
from pathlib import Path

class LipProcessor:
    def __init__(self, vocabulary=None):
        """Initialize Face Detection + Landmark Detection"""
        print("=" * 60)
        print("LIP PROCESSOR INITIALIZING...")
        print("=" * 60)

        # Haar cascade for face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        # 68-point face landmark detector
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lbfmodel.yaml')
        model_path = os.path.normpath(model_path)

        self.facemark = None
        if os.path.exists(model_path):
            try:
                self.facemark = cv2.face.createFacemarkLBF()
                self.facemark.loadModel(model_path)
                print(f"✅ FacemarkLBF loaded from {model_path}")
            except Exception as e:
                print(f"⚠️ Could not load FacemarkLBF: {e}")
                self.facemark = None
        else:
            print(f"⚠️ lbfmodel.yaml not found at {model_path}")

        # 68-point landmark indices
        # Outer lip: 48-59 (12 points)
        # Inner lip: 60-67 (8 points)
        # Jaw: 0-16 (17 points)
        # Nose bottom: 31-35
        self.outer_lip_idx = list(range(48, 60))
        self.inner_lip_idx = list(range(60, 68))
        self.jaw_idx = list(range(0, 17))

        self.target_width = 128
        self.target_height = 64
        self.padding = 25

        # Performance
        self.frame_count = 0
        self.fps = 0
        self.fps_timer = time.time()

        # Store raw landmark data for the lip reader
        self.last_lip_landmarks = None

        # Vocabulary for display overlay
        self.vocabulary = vocabulary or []

        Path("outputs").mkdir(exist_ok=True)

        print(f"✅ Target size: {self.target_width}x{self.target_height}")
        print("✅ Ready!\n")

    def get_lip_region(self, frame):
        """Main function - returns lip crop, display frame, face status, bbox"""
        display = frame.copy()
        h, w = frame.shape[:2]
        lip_crop = None
        face_detected = False
        bbox = None
        self.last_lip_landmarks = None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Equalize histogram for better detection in varying light
        gray = cv2.equalizeHist(gray)

        # Detect faces
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        if len(faces) > 0:
            face_detected = True
            face = max(faces, key=lambda f: f[2] * f[3])
            fx, fy, fw, fh = face
            faces_rect = np.array([[fx, fy, fw, fh]])

            # Try to get 68-point landmarks
            if self.facemark is not None:
                try:
                    ok, landmarks_list = self.facemark.fit(gray, faces_rect)
                    if ok and len(landmarks_list) > 0:
                        landmarks = landmarks_list[0][0]  # shape: (68, 2)

                        # All lip points
                        outer_lips = landmarks[48:60].astype(int)
                        inner_lips = landmarks[60:68].astype(int)
                        all_lip_pts = np.vstack([outer_lips, inner_lips])

                        # Jaw points for chin tracking
                        jaw_pts = landmarks[0:17].astype(int)
                        chin_pt = landmarks[8].astype(int)
                        nose_bottom = landmarks[33].astype(int)

                        # --- Compute detailed lip features ---
                        outer_f = landmarks[48:60].astype(np.float64)
                        inner_f = landmarks[60:68].astype(np.float64)

                        # Horizontal distance (lip width): point 48 to 54
                        lip_width = np.linalg.norm(outer_f[0] - outer_f[6])

                        # Vertical distances (inner lip opening)
                        v1 = np.linalg.norm(inner_f[1] - inner_f[7])  # 61-67
                        v2 = np.linalg.norm(inner_f[2] - inner_f[6])  # 62-66
                        v3 = np.linalg.norm(inner_f[3] - inner_f[5])  # 63-65

                        # Outer lip height
                        ov1 = np.linalg.norm(outer_f[2] - outer_f[10])  # 50-58
                        ov2 = np.linalg.norm(outer_f[3] - outer_f[9])   # 51-57
                        ov3 = np.linalg.norm(outer_f[4] - outer_f[8])   # 52-56

                        # MAR (Mouth Aspect Ratio)
                        mar = (v1 + v2 + v3) / (3.0 * lip_width) if lip_width > 0 else 0.0

                        # Outer MAR (includes lip thickness)
                        outer_mar = (ov1 + ov2 + ov3) / (3.0 * lip_width) if lip_width > 0 else 0.0

                        # Lip spread: width relative to face width
                        spread = lip_width / fw if fw > 0 else 0.0

                        # Lip corner angles (angle of line from center to corners)
                        center = np.mean(outer_f, axis=0)
                        left_angle = math.atan2(outer_f[0][1] - center[1], outer_f[0][0] - center[0])
                        right_angle = math.atan2(outer_f[6][1] - center[1], outer_f[6][0] - center[0])

                        # Upper lip protrusion (how much upper lip extends)
                        upper_lip_top = outer_f[3]     # point 51 (top center of upper lip)
                        upper_lip_bot = inner_f[2]     # point 62 (bottom center of upper lip)
                        upper_thickness = np.linalg.norm(upper_lip_top - upper_lip_bot)

                        # Lower lip protrusion
                        lower_lip_top = inner_f[6]     # point 66 (top center of lower lip)
                        lower_lip_bot = outer_f[9]     # point 57 (bottom center of lower lip)
                        lower_thickness = np.linalg.norm(lower_lip_top - lower_lip_bot)

                        # Jaw drop: distance from nose bottom to chin
                        jaw_drop = np.linalg.norm(chin_pt.astype(float) - nose_bottom.astype(float))
                        jaw_drop_norm = jaw_drop / fh if fh > 0 else 0.0

                        # Create lip mask for motion analysis
                        lip_mask = np.zeros((h, w), dtype=np.uint8)
                        hull = cv2.convexHull(all_lip_pts)
                        cv2.fillConvexPoly(lip_mask, hull, 255)

                        # Mouth opening area
                        inner_hull = cv2.convexHull(inner_lips)
                        mouth_area = cv2.contourArea(inner_hull)
                        face_area = fw * fh
                        mouth_area_ratio = mouth_area / face_area if face_area > 0 else 0.0

                        # Store comprehensive landmark data
                        self.last_lip_landmarks = {
                            "outer": landmarks[48:60].copy(),
                            "inner": landmarks[60:68].copy(),
                            "all": all_lip_pts.copy(),
                            "jaw": landmarks[0:17].copy(),
                            "chin": landmarks[8].copy(),
                            "nose_bottom": landmarks[33].copy(),
                            "face_width": float(fw),
                            "face_height": float(fh),
                            # Pre-computed features
                            "mar": float(mar),
                            "outer_mar": float(outer_mar),
                            "spread": float(spread),
                            "lip_width": float(lip_width),
                            "inner_v1": float(v1),
                            "inner_v2": float(v2),
                            "inner_v3": float(v3),
                            "upper_thickness": float(upper_thickness),
                            "lower_thickness": float(lower_thickness),
                            "jaw_drop": float(jaw_drop_norm),
                            "mouth_area_ratio": float(mouth_area_ratio),
                            "left_corner_angle": float(left_angle),
                            "right_corner_angle": float(right_angle),
                            "lip_mask": lip_mask,
                        }

                        # Compute bounding box
                        x1 = max(0, np.min(all_lip_pts[:, 0]) - self.padding)
                        x2 = min(w, np.max(all_lip_pts[:, 0]) + self.padding)
                        y1 = max(0, np.min(all_lip_pts[:, 1]) - self.padding)
                        y2 = min(h, np.max(all_lip_pts[:, 1]) + self.padding)

                        if x2 > x1 + 10 and y2 > y1 + 5:
                            bbox = (int(x1), int(y1), int(x2), int(y2))

                            # Draw ALL landmarks on display for visual feedback
                            # Outer lip - green dots
                            for pt in outer_lips:
                                cv2.circle(display, tuple(pt), 3, (0, 255, 0), -1)
                            # Inner lip - cyan dots
                            for pt in inner_lips:
                                cv2.circle(display, tuple(pt), 3, (0, 255, 255), -1)
                            # Jaw line - subtle blue
                            for i in range(len(jaw_pts) - 1):
                                cv2.line(display, tuple(jaw_pts[i]), tuple(jaw_pts[i + 1]),
                                         (200, 150, 50), 1)
                            # Chin point - red
                            cv2.circle(display, tuple(chin_pt), 4, (0, 0, 255), -1)
                            # Nose bottom - yellow
                            cv2.circle(display, tuple(nose_bottom), 3, (0, 255, 255), -1)

                            # Draw lip contour
                            cv2.polylines(display, [outer_lips], True, (0, 255, 0), 1)
                            cv2.polylines(display, [inner_lips], True, (0, 255, 255), 1)

                            # Lip ROI box
                            cv2.rectangle(display, (int(x1), int(y1)),
                                          (int(x2), int(y2)), (0, 255, 0), 2)

                            # Show MAR value on display
                            cv2.putText(display, f"MAR: {mar:.3f}",
                                        (int(x1), int(y1) - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                            # Crop and process
                            crop = frame[int(y1):int(y2), int(x1):int(x2)]
                            if crop.size > 0:
                                crop = cv2.resize(crop, (self.target_width, self.target_height))
                                lip_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

                except Exception as e:
                    pass  # Fall through to Haar estimation

            # Fallback: estimate lip region from face bounding box
            if lip_crop is None:
                lip_y = fy + int(fh * 0.6)
                lip_h = int(fh * 0.3)
                lip_x = fx + int(fw * 0.15)
                lip_w = int(fw * 0.7)

                bbox = (lip_x, lip_y, lip_x + lip_w, lip_y + lip_h)
                cv2.rectangle(display, (lip_x, lip_y),
                              (lip_x + lip_w, lip_y + lip_h), (0, 255, 0), 2)

                crop = frame[lip_y:lip_y + lip_h, lip_x:lip_x + lip_w]
                if crop.size > 0:
                    crop = cv2.resize(crop, (self.target_width, self.target_height))
                    lip_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # FPS calculation
        self.frame_count += 1
        if time.time() - self.fps_timer >= 1.0:
            self.fps = self.frame_count
            self.frame_count = 0
            self.fps_timer = time.time()

        # --- Draw vocabulary overlay at top ---
        if self.vocabulary:
            # Semi-transparent banner at top
            overlay = display.copy()
            cv2.rectangle(overlay, (0, 0), (w, 32), (13, 17, 23), -1)
            display = cv2.addWeighted(overlay, 0.7, display, 0.3, 0)

            vocab_text = "WORDS: " + " | ".join(self.vocabulary)
            # Truncate if too long
            max_chars = w // 7
            if len(vocab_text) > max_chars:
                vocab_text = vocab_text[:max_chars - 3] + "..."
            cv2.putText(display, vocab_text, (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 220, 255), 1, cv2.LINE_AA)

        # Status text
        status = "FACE DETECTED" if face_detected else "NO FACE"
        landmarks_status = " [68-LMK]" if self.last_lip_landmarks is not None else ""
        color = (0, 255, 0) if face_detected else (0, 0, 255)
        cv2.putText(display, status + landmarks_status, (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(display, f"FPS: {self.fps}", (10, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return lip_crop, display, face_detected, bbox

    def release(self):
        """Clean up"""
        print("✅ Resources released")


# Test
if __name__ == "__main__":
    vocab = ["hello", "yes", "no", "help", "please", "thank", "you",
             "water", "stop", "go", "what", "how", "okay", "sorry"]
    detector = LipProcessor(vocabulary=vocab)
    cap = cv2.VideoCapture(0)

    print("\n📸 Testing... Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        lip, disp, detected, box = detector.get_lip_region(frame)
        cv2.imshow('Lip Detection Test', disp)

        if lip is not None:
            cv2.imshow('Lip Crop (128x64)', lip)

        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.release()