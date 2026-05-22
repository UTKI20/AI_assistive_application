import sys
import time
from PyQt6.QtWidgets import QApplication, QWidget, QPushButton, QLabel, QVBoxLayout
from PyQt6.QtGui import QPixmap

from speech_input import get_voice_command
from webcam_capture import capture_image
from caption_engine import answer_user_question
from speech_output import speak_text


class AssistiveAIApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Assistive AI Desktop Assistant")
        self.setGeometry(200, 100, 900, 700)

        self.setStyleSheet("""
            QWidget {
                background-color: #1e1e2f;
                color: white;
                font-family: Segoe UI;
                font-size: 14px;
            }

            QLabel {
                padding: 8px;
            }

            QPushButton {
                background-color: #4a90e2;
                color: white;
                border-radius: 10px;
                padding: 12px;
                font-size: 15px;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #357ABD;
            }

            QPushButton:disabled {
                background-color: gray;
            }
        """)
        self.setWindowTitle("Assistive AI Desktop MVP")
        self.setGeometry(200, 200, 700, 600)

        self.last_caption = ""

        # GUI widgets
        self.status_label = QLabel("Press Start Listening and say a valid command")
        self.image_label = QLabel()
        self.status_label = QLabel("Press Start Listening and say a valid command")

        self.image_label = QLabel()
        self.image_label.setFixedSize(600, 350)
        self.image_label.setStyleSheet("""
            border: 2px solid #4a90e2;
            border-radius: 15px;
            background-color: #2c2c3e;
        """)

        self.caption_label = QLabel("Caption will appear here")

        self.status_label.setStyleSheet("""
            font-size: 16px;
            font-weight: bold;
            color: #00d4ff;
        """)

        self.caption_label.setStyleSheet("""
            background-color: #2c2c3e;
            border-radius: 12px;
            padding: 15px;
            font-size: 16px;
        """)

        self.button = QPushButton("Start Listening")
        self.button.clicked.connect(self.run_pipeline)

        self.repeat_button = QPushButton("Speak Again")
        self.repeat_button.clicked.connect(self.repeat_caption)

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(self.status_label)
        layout.addWidget(self.image_label)
        layout.addWidget(self.caption_label)
        from PyQt6.QtWidgets import QHBoxLayout
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.button)
        button_layout.addWidget(self.repeat_button)

        layout.addLayout(button_layout)

        self.setLayout(layout)

    def run_pipeline(self):
        self.button.setEnabled(False)

        try:
            # Step 1: Voice input
            self.status_label.setText("Listening...")
            command = get_voice_command()



            # Step 2: Webcam capture
            self.status_label.setText("Capturing image...")
            image_path = capture_image()

            pixmap = QPixmap(image_path)
            self.image_label.setPixmap(pixmap.scaledToWidth(450))

            # Step 3: BLIP inference with latency

            self.status_label.setText("Generating caption...")
            start = time.time()

            caption = answer_user_question(command, image_path)

            latency = time.time() - start
            print(f"BLIP Latency: {latency:.2f} sec")

            # Step 4: Update GUI
            self.last_caption = caption
            self.caption_label.setText(f"Caption: {caption}")

            # Step 5: Speech output
            self.status_label.setText(f"Speaking... ({latency:.2f}s)")
            speak_text(caption)

            self.status_label.setText(f"Done in {latency:.2f}s")

        except Exception as e:
            self.status_label.setText(f"Error: {str(e)}")

        finally:
            self.button.setEnabled(True)

    def repeat_caption(self):
        if self.last_caption:
            speak_text(self.last_caption)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AssistiveAIApp()
    window.show()
    sys.exit(app.exec())