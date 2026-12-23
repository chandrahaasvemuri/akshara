"""
ocr_engine.py — PaddleOCR GPU worker thread and rotation fallback logic.
"""

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from analyzer import Profiler
from postprocess import FileManager, OCRParser
from preprocess import AdaptivePreprocessor


def process_with_rotation_fallback(paddle_image, ocr_engine):
    """Run OCR directly; if no text is found, try 90/180/270-degree rotations."""
    results = ocr_engine.ocr(paddle_image)
    text, block_count = OCRParser.parse(results)

    if block_count > 0 and len(text.strip()) > 0:
        return results, text, block_count, 0

    rotations = [
        (cv2.ROTATE_90_CLOCKWISE, 90),
        (cv2.ROTATE_180, 180),
        (cv2.ROTATE_90_COUNTERCLOCKWISE, 270)
    ]

    best_results = results
    best_text = text
    best_block_count = block_count
    best_angle = 0

    for cv2_rot, angle in rotations:
        rotated_image = cv2.rotate(paddle_image, cv2_rot)
        temp_results = ocr_engine.ocr(rotated_image)
        temp_text, temp_block_count = OCRParser.parse(temp_results)

        if temp_block_count > best_block_count:
            best_results = temp_results
            best_text = temp_text
            best_block_count = temp_block_count
            best_angle = angle
            if best_block_count >= 2:
                break

    return best_results, best_text, best_block_count, best_angle


class AsyncEngineWorker(QObject):
    """Runs PaddleOCR initialization and inference on a background QThread to keep the GUI responsive."""
    engine_ready = Signal()
    result_ready = Signal(str, dict, str)
    error_raised = Signal(str)

    def __init__(self):
        super().__init__()
        self.ocr_engine = None
        self.ocr_engine_chassis = None

    @Slot()
    def initialize_engine(self):
        """Load standard and chassis-tuned PaddleOCR engines onto GPU and perform a warmup pass."""
        try:
            import paddle
            from paddleocr import PaddleOCR

            if paddle.device.is_compiled_with_cuda():
                paddle.device.set_device('gpu:0')

            self.ocr_engine = PaddleOCR(
                lang='en', ocr_version='PP-OCRv6',
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                text_det_limit_side_len=2304,
                text_det_limit_type='max',
                text_det_thresh=0.20,
                text_det_box_thresh=0.40,
                text_det_unclip_ratio=2.0,
                text_recognition_batch_size=32,
            )

            self.ocr_engine_chassis = PaddleOCR(
                lang='en', ocr_version='PP-OCRv6',
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                text_det_limit_side_len=2304,
                text_det_limit_type='max',
                text_det_thresh=0.18,
                text_det_box_thresh=0.30,
                text_det_unclip_ratio=2.4,
                text_recognition_batch_size=32,
            )

            synthetic_warmup = np.zeros((120, 400, 3), dtype=np.uint8)
            cv2.putText(
                synthetic_warmup, 'WARMUP_123', (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4
            )
            _ = self.ocr_engine.ocr(synthetic_warmup)
            _ = self.ocr_engine_chassis.ocr(synthetic_warmup)

            self.engine_ready.emit()
        except ImportError:
            self.error_raised.emit('Required OCR libraries (PaddleOCR/PaddlePaddle) not found.')
        except Exception as e:
            self.error_raised.emit(f'Failed to initialize OCR engine: {e}')

    @Slot(str, str)
    def process_image(self, image_path, save_dir):
        """Load, preprocess, run OCR with rotation fallback, save output, and emit results."""
        if not self.ocr_engine or not self.ocr_engine_chassis:
            self.error_raised.emit('OCR Engine is not initialized.')
            return

        profiler = Profiler()
        try:
            profiler.start('load')
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            profiler.stop('load')
            if image is None:
                self.error_raised.emit('Failed to load image file.')
                return

            profiler.start('preprocess')
            paddle_image, stats = AdaptivePreprocessor.preprocess(image)
            profiler.stop('preprocess')

            profiler.start('ocr_and_parse')
            engine_to_use = self.ocr_engine_chassis if stats.img_type == 'dark_stamped_chassis' else self.ocr_engine
            results, text, block_count, applied_angle = process_with_rotation_fallback(
                paddle_image, engine_to_use
            )
            profiler.stop('ocr_and_parse')

            stats_dictionary = {
                'type':       stats.img_type,
                'brightness': stats.brightness,
                'contrast':   stats.contrast,
                'blur':       stats.blur,
                'entropy':    stats.entropy,
                'edges':      stats.edge_density,
                'skew':       stats.skew_angle,
                'blocks':     block_count,
            }

            if text.strip():
                profiler.start('save')
                FileManager.save(text, save_dir)
                profiler.stop('save')

            self.result_ready.emit(text, stats_dictionary, profiler.print_to_string())

        except Exception as error:
            self.error_raised.emit(f'Image processing error: {error}')
