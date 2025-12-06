import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import tensorflow as tf
import threading

# -------------------------------------------------------------
# LOAD MODEL
# -------------------------------------------------------------
MODEL_PATH = "best_model.h5"  # recommended new format
model = tf.keras.models.load_model(MODEL_PATH)
CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# -------------------------------------------------------------
# Preprocess Image
# -------------------------------------------------------------
def preprocess_image(img_path):
    img = cv2.imread(img_path)

    if img is None:
        raise ValueError("Image not found or invalid format")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (48, 48))
    normalized = resized / 255.0
    input_img = normalized.reshape(1, 48, 48, 1)

    return img, input_img


# -------------------------------------------------------------
# Predict Emotion
# -------------------------------------------------------------
def predict_emotion_from_image(img_path):
    original, processed = preprocess_image(img_path)
    preds = model.predict(processed)
    label_index = np.argmax(preds)
    return CLASSES[label_index], original


# -------------------------------------------------------------
# TKINTER APP
# -------------------------------------------------------------
class EmotionApp:
    def __init__(self, root):
        self.root = root
        root.title("Facial Expression Recognition")
        root.geometry("900x700")
        root.configure(bg="#1e1e1e")

        tk.Label(
            root,
            text="Facial Expression Recognition System",
            font=("Helvetica", 26, "bold"),
            fg="white",
            bg="#1e1e1e",
        ).pack(pady=20)

        # IMAGE DISPLAY FRAME
        self.display_frame = tk.LabelFrame(
            root,
            text="Output Display",
            font=("Helvetica", 14),
            bg="#2a2a2a",
            fg="white",
            bd=3,
        )
        self.display_frame.pack(pady=10)

        self.image_label = tk.Label(self.display_frame, bg="#2a2a2a")
        self.image_label.pack()

        # RESULT LABEL
        self.result_label = tk.Label(
            root,
            text="Prediction: ",
            font=("Helvetica", 22, "bold"),
            fg="#00ff88",
            bg="#1e1e1e",
        )
        self.result_label.pack(pady=15)

        # BUTTON FRAME
        button_frame = tk.Frame(root, bg="#1e1e1e")
        button_frame.pack(pady=20)

        tk.Button(
            button_frame,
            text="Select Image",
            command=self.open_image,
            font=("Helvetica", 14),
            bg="#0078ff",
            fg="white",
            width=15,
        ).grid(row=0, column=0, padx=10)

        tk.Button(
            button_frame,
            text="Live Detection",
            command=self.start_live_detection,
            font=("Helvetica", 14),
            bg="#00cc66",
            fg="white",
            width=15,
        ).grid(row=0, column=1, padx=10)

        tk.Button(
            button_frame,
            text="Stop Live",
            command=self.stop_live_detection,
            font=("Helvetica", 14),
            bg="#ff9933",
            fg="white",
            width=15,
        ).grid(row=0, column=2, padx=10)

        tk.Button(
            button_frame,
            text="Exit",
            command=root.quit,
            font=("Helvetica", 14),
            bg="#ff4444",
            fg="white",
            width=15,
        ).grid(row=0, column=3, padx=10)

        # Live detection state
        self.running_live = False
        self.cap = None

    # ---------------------------------------------------------------------
    # IMAGE DETECTION
    # ---------------------------------------------------------------------
    def open_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png")],
        )

        if not file_path:
            return

        try:
            emotion, original_img = predict_emotion_from_image(file_path)

            # display image
            img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
            img_pil = img_pil.resize((400, 400))
            img_tk = ImageTk.PhotoImage(img_pil)

            self.image_label.config(image=img_tk)
            self.image_label.image = img_tk

            self.result_label.config(text=f"Prediction: {emotion}")

        except Exception as e:
            messagebox.showerror("Error", str(e))

    # ---------------------------------------------------------------------
    # LIVE DETECTION
    # ---------------------------------------------------------------------
    def start_live_detection(self):
        if self.running_live:
            return

        self.running_live = True
        self.cap = cv2.VideoCapture(0)

        threading.Thread(target=self.live_loop, daemon=True).start()

    def live_loop(self):
        while self.running_live:
            ret, frame = self.cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, 1.3, 5)

            for x, y, w, h in faces:
                face = gray[y:y + h, x:x + w]
                face_resized = cv2.resize(face, (48, 48))
                face_norm = face_resized / 255.0
                face_input = face_norm.reshape(1, 48, 48, 1)

                preds = model.predict(face_input, verbose=0)
                emotion = CLASSES[np.argmax(preds)]

                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                cv2.putText(
                    frame,
                    emotion,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 0, 0),
                    2,
                )

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(frame_rgb)
            img_pil = img_pil.resize((400, 400))
            img_tk = ImageTk.PhotoImage(img_pil)

            self.image_label.config(image=img_tk)
            self.image_label.image = img_tk

            self.result_label.config(text="Live Detection Running...")

        if self.cap:
            self.cap.release()

    # ---------------------------------------------------------------------
    # STOP LIVE DETECTION
    # ---------------------------------------------------------------------
    def stop_live_detection(self):
        self.running_live = False
        self.result_label.config(text="Prediction: ")


# -------------------------------------------------------------
# RUN APP
# -------------------------------------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = EmotionApp(root)
    root.mainloop()
