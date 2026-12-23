"""
main.py — Entry point and PySide6 GUI window for the GPU-accelerated OCR app.
"""

import os
import sys

# Must be called before importing paddle / paddleocr
from config import configure_paddle_env
configure_paddle_env()

from PySide6.QtCore import QThread, Signal, Slot
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow

from ocr_engine import AsyncEngineWorker

try:
    from ui_form import Ui_MainWindow
except ImportError:
    class Ui_MainWindow:
        def setupUi(self, obj): pass


class MainWindow(QMainWindow):
    """Main PySide6 GUI window managing user actions and communication with AsyncEngineWorker."""
    request_processing = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.image_path      = None
        self.engine_is_ready = False
        self.is_processing   = False

        self.worker_thread = QThread()
        self.worker        = AsyncEngineWorker()
        self.worker.moveToThread(self.worker_thread)

        self.worker_thread.started.connect(self.worker.initialize_engine)
        self.worker.engine_ready.connect(self.on_engine_warmed)
        self.worker.result_ready.connect(self.on_processing_finished)
        self.worker.error_raised.connect(self.on_processing_error)
        self.request_processing.connect(self.worker.process_image)

        self.worker_thread.start()

        if hasattr(self.ui, 'upload'):      self.ui.upload.clicked.connect(self.upload)
        if hasattr(self.ui, 'process'):     self.ui.process.clicked.connect(self.process)
        if hasattr(self.ui, 'textBrowser'): self.ui.textBrowser.setText('Starting OCR Engine...')
        self.set_process_enabled(False)

    def set_text(self, text):
        """Safely update the UI text browser."""
        if hasattr(self.ui, 'textBrowser'):
            self.ui.textBrowser.setText(text)

    def set_process_enabled(self, enabled):
        """Safely enable or disable the Process button."""
        if hasattr(self.ui, 'process'):
            self.ui.process.setEnabled(enabled)

    @Slot()
    def on_engine_warmed(self):
        """Enable processing once the OCR engines finish GPU warmup."""
        self.engine_is_ready = True
        self.set_process_enabled(True)
        self.set_text('System ready. Choose an image to begin.')

    def upload(self):
        """Open a file dialog to select an input image."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'Select Image', '',
            'Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.avif *.heic)'
        )
        if file_path:
            self.image_path = file_path
            self.set_text(os.path.basename(file_path))

    def process(self):
        """Validate state and dispatch the selected image to the background OCR worker."""
        if not self.engine_is_ready or self.is_processing:
            return
        if not self.image_path:
            self.set_text('Please select an image first.')
            return
        self.is_processing = True
        self.set_process_enabled(False)
        self.set_text('Processing image on GPU...')
        self.request_processing.emit(
            self.image_path,
            os.path.dirname(os.path.abspath(__file__))
        )

    @Slot(str, dict, str)
    def on_processing_finished(self, text, stats_dictionary, profiler_string):
        """Display extracted OCR text when the worker finishes."""
        self.set_text(text if text.strip() else 'No text found.')
        self.is_processing = False
        # Uncomment below to re-enable repeat runs or print detailed diagnostics:
        # self.set_process_enabled(True)
        # print(f"\nType         : {stats_dictionary['type']}")
        # print(f"Brightness   : {stats_dictionary['brightness']:.2f}")
        # print(f"Contrast     : {stats_dictionary['contrast']:.2f}")
        # print(f"Blur         : {stats_dictionary['blur']:.2f}")
        # print(f"Entropy      : {stats_dictionary['entropy']:.2f}")
        # print(f"Edges        : {stats_dictionary['edges']:.4f}")
        # print(f"Skew         : {stats_dictionary['skew']:.2f}")
        # print(f"Blocks       : {stats_dictionary['blocks']}\n")
        # print(profiler_string)

    @Slot(str)
    def on_processing_error(self, error_message):
        """Display error message and reset processing state so the user can retry."""
        self.set_text(error_message)
        self.is_processing = False
        self.set_process_enabled(True)

    def closeEvent(self, event):
        """Cleanly shut down the background OCR thread before closing the window."""
        self.set_process_enabled(False)
        self.worker_thread.requestInterruption()
        self.worker_thread.quit()
        self.worker_thread.wait(5000)
        super().closeEvent(event)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
