import cv2
import numpy as np
from PIL import Image
import customtkinter as ctk
import threading
import time
import sys
import os
import traceback

# Paths setup
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from src.lip_processor import LipProcessor  # Member 1
    from lip_reader import LipReadingModel      # Member 2
    from app_interface import SilentSpeakerApp  # Member 4
except ImportError as e:
    print(f"❌ Error: Files missing! {e}")
    sys.exit(1)

class SilentSpeakerMain:
    def __init__(self):
        print("🚀 Starting Silent Speaker...")
        self.app = SilentSpeakerApp()
        
        # Start our own camera (app no longer opens one)
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not self.cap.isOpened():
            print("❌ Error: Could not open camera!")
            sys.exit(1)

        # Initialize AI reader first to get vocabulary
        self.reader = LipReadingModel()

        # Initialize lip detector with vocabulary for overlay display
        self.detector = LipProcessor(vocabulary=self.reader.vocabulary)
        
        self.latest_frame = None
        self.current_word = "SYSTEM READY"
        self.current_confidence = 0.0
        self.running = True
        self.is_predicting = False

        # --- Timing controls ---
        self.session_start_time = 0.0
        self.initial_delay = 3.0            # 3 second calibration + preparation
        self.last_prediction_time = 0.0
        self.prediction_cooldown = 1.85     # 1.85 seconds between predictions
        self.word_display_until = 0.0
        self.word_hold_duration = 1.85      # Hold each predicted word for 1.85 seconds
        self.collecting_frames = False
        self.session_ready = False
        
        self.app.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Override the toggle_session to hook into timing
        original_toggle = self.app.toggle_session
        def patched_toggle():
            original_toggle()
            if self.app.is_recording:
                self.on_session_start()
            else:
                self.on_session_stop()
        self.app.btn_start.configure(command=patched_toggle)

        # Thread 1: Camera & Vision Processing
        threading.Thread(target=self.camera_thread, daemon=True).start()
        
        # Start Display Loop
        self.update_display()

    def on_session_start(self):
        """Called when user starts a session"""
        self.session_start_time = time.time()
        self.session_ready = False
        self.collecting_frames = False
        self.last_prediction_time = 0.0
        self.current_word = "CALIBRATING..."
        self.current_confidence = 0.0
        self.reader.clear_buffer()
        self.reader.reset_calibration()
        print(f"⏳ Session started — calibrating for {self.initial_delay:.0f}s (keep mouth closed)...")

    def on_session_stop(self):
        """Called when user stops a session"""
        self.session_ready = False
        self.collecting_frames = False
        self.reader.clear_buffer()
        self.current_word = "SESSION PAUSED"
        self.current_confidence = 0.0
        print("⏸️ Session stopped")

    def camera_thread(self):
        """Camera reading and AI processing in background"""
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                # Member 1: Lip Detection
                lip_crop, display_frame, face_detected, _ = self.detector.get_lip_region(frame)
                
                # Only process predictions when session is active
                if self.app.is_recording:
                    now = time.time()
                    
                    # Phase 1: Calibration (initial delay)
                    if not self.session_ready:
                        elapsed = now - self.session_start_time
                        if elapsed >= self.initial_delay:
                            self.session_ready = True
                            self.collecting_frames = True
                            self.reader.clear_buffer()
                            self.current_word = "LISTENING..."
                            if self.reader.calibrated:
                                print("✅ Calibrated & ready! Listening for speech...")
                            else:
                                print("✅ Ready to predict! (using default baseline)")
                        else:
                            remaining = self.initial_delay - elapsed
                            self.current_word = f"CALIBRATING... ({int(remaining)+1}s)"
                            # Feed calibration data during preparation
                            if face_detected and self.detector.last_lip_landmarks is not None:
                                self.reader.calibrate(self.detector.last_lip_landmarks)
                    
                    # Phase 2: Active prediction
                    elif self.session_ready:
                        if face_detected and lip_crop is not None:
                            self.reader.add_frame(lip_crop, self.detector.last_lip_landmarks)
                            
                            # Check if we should predict
                            time_since_last = now - self.last_prediction_time
                            buffer_full = len(self.reader.buffer) >= self.reader.sequence_length
                            cooldown_passed = time_since_last >= self.prediction_cooldown
                            word_display_done = now >= self.word_display_until
                            
                            if buffer_full and cooldown_passed and word_display_done and not self.is_predicting:
                                threading.Thread(target=self.predict_async, daemon=True).start()
                        
                        elif not face_detected:
                            try:
                                self.app.update_status("NO FACE DETECTED", "#F85149")
                            except Exception:
                                pass
                
                self.latest_frame = display_frame
            time.sleep(0.01)

    def predict_async(self):
        """Run prediction in background thread"""
        self.is_predicting = True
        try:
            res = self.reader.predict()
            now = time.time()
            
            if res["is_valid"]:
                self.current_word = res["text"].upper()
                self.current_confidence = res["confidence"]
                self.last_prediction_time = now
                self.word_display_until = now + self.word_hold_duration
                print(f"🗣️ Predicted: {self.current_word} (confidence: {self.current_confidence:.2f})")
                
                # Clear buffer after prediction so next prediction uses fresh frames
                self.reader.clear_buffer()
            else:
                self.current_confidence = res.get("raw_confidence", 0.0)
                
        except Exception as e:
            print(f"⚠️ Prediction error: {e}")
            traceback.print_exc()
        self.is_predicting = False

    def update_display(self):
        """Pure UI refresh (No heavy logic)"""
        if self.latest_frame is not None:
            # Conversion to RGB for UI
            img = cv2.cvtColor(self.latest_frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img)
            img_ctk = ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=(640, 480))
            
            try:
                # Update video feed
                self.app.video_label.configure(image=img_ctk)
                
                # Update prediction text and confidence when recording
                if self.app.is_recording:
                    self.app.output_text.configure(text=self.current_word)
                    self.app.update_confidence(self.current_confidence)
                    if self.session_ready:
                        self.app.update_status("AI LISTENING...")
            except Exception as e:
                print(f"⚠️ Display error: {e}")

        if self.running:
            self.app.after(15, self.update_display)

    def on_closing(self):
        self.running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        try:
            self.detector.release()
        except Exception:
            pass
        self.app.destroy()
        sys.exit()

if __name__ == "__main__":
    project = SilentSpeakerMain()
    project.app.mainloop()