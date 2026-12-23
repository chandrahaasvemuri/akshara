"""
config.py — Runtime environment flags, OCR parameters, and pre-allocated OpenCV objects.
"""

import os
import cv2
import numpy as np


def configure_paddle_env():
    """Configure Paddle runtime environment variables before importing paddle/paddleocr."""
    # Enable MKLDNN on CPU fallback ops for faster non-GPU operations.
    os.environ['PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT'] = '1'
    # Use auto_growth memory allocation to avoid reserving all VRAM upfront.
    os.environ['FLAGS_allocator_strategy'] = 'auto_growth'
    # Cap GPU memory fraction at 75% to leave headroom for the OS and display.
    os.environ['FLAGS_fraction_of_gpu_memory_to_use'] = '0.75'


# ---------------------------------------------------------------------------
# Pre-allocated OpenCV Reusable Objects (avoids repeated per-frame allocation)
# ---------------------------------------------------------------------------

# Contrast Limited Adaptive Histogram Equalization (CLAHE) presets
CLAHE_LOW = cv2.createCLAHE(2.0, (8, 8))
CLAHE_MED = cv2.createCLAHE(3.0, (8, 8))
CLAHE_BW  = cv2.createCLAHE(2.5, (8, 8))

# Morphological structuring kernels for illumination normalization & plate detection
KERNEL_31   = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
KERNEL_19_7 = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 7))
KERNEL_21_5 = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 5))
KERNEL_17_5 = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
KERNEL_15   = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))

# Standard 3x3 sharpening convolution kernel
SHARP_MED = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)

# Preprocessing defaults
TARGET_LONG_SIDE   = 2304
DARK_CLOSE_SCALE   = 2.0
DARK_DISTANT_SCALE = 3.0
ENGRAVED_SCALE     = 2.0
BORDER_SIZE        = 40
ANALYSIS_LONG_SIDE = 800
