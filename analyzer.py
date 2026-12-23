"""
analyzer.py — Image statistics dataclass, pipeline profiler, and image analyzer.
"""

import time
from dataclasses import dataclass
import cv2
import numpy as np

from config import ANALYSIS_LONG_SIDE


@dataclass(slots=True)
class ImageStats:
    """Stores computed image metrics, classification flags, and cached arrays."""
    gray: np.ndarray | None = None              # Full-resolution grayscale image
    height: int = 0                             # Original image height in pixels
    width: int = 0                              # Original image width in pixels
    brightness: float = 0.0                     # Mean pixel intensity (0–255)
    contrast: float = 0.0                       # Standard deviation of pixel intensity
    blur: float = 0.0                           # Laplacian variance (lower = blurrier)
    entropy: float = 0.0                        # Shannon entropy of the intensity histogram
    edge_density: float = 0.0                   # Fraction of pixels detected as Canny edges
    dynamic_range: float = 0.0                  # Difference between 95th and 5th percentiles
    dark_ratio: float = 0.0                     # Fraction of dark pixels (< 35)
    bright_ratio: float = 0.0                   # Fraction of bright pixels (> 220)
    skew_angle: float = 0.0                     # Estimated text skew angle in degrees
    noise_level: float = 0.0                    # Std dev of high-frequency noise residual
    low_light: bool = False                     # True if mean brightness < 65
    noisy: bool = False                         # True if noise_level > 12
    blurry: bool = False                        # True if blur metric < 80
    high_res: bool = False                      # True if either dimension > 3000 px
    bw: bool = False                            # True if image is predominantly black-and-white
    reflective: bool = False                    # True if strong highlights & high contrast
    has_bright_label_band: bool = False         # True if any row has mean intensity > 140
    img_type: str = 'standard'                  # Assigned preprocessing category
    cached_small_gray: np.ndarray | None = None # Downscaled grayscale copy reused downstream


class Profiler:
    """Lightweight high-resolution timer for profiling pipeline stages in milliseconds."""
    __slots__ = ('timers', 'result')

    def __init__(self):
        self.timers = {}
        self.result = {}

    def start(self, name):
        """Record the start timestamp (in nanoseconds) for a named stage."""
        self.timers[name] = time.perf_counter_ns()

    def stop(self, name):
        """Compute and store elapsed time (in milliseconds) for a named stage."""
        if name in self.timers:
            self.result[name] = (time.perf_counter_ns() - self.timers[name]) / 1_000_000.0

    def print_to_string(self):
        """Format all recorded stage timings into a readable summary table."""
        output = []
        total = 0.0
        for name, duration in self.result.items():
            output.append(f'{name:<18}{duration:7.2f} ms')
            # Exclude disk I/O load time from core processing total
            if name != 'load':
                total += duration
        output.append('-' * 32)
        output.append(f"{'TOTAL':<18}{total:7.2f} ms")
        return '\n'.join(output)


class ImageAnalyzer:
    """Computes fast statistical features to classify image conditions for adaptive OCR."""
    __slots__ = ()
    ANALYSIS_LONG_SIDE = ANALYSIS_LONG_SIDE

    @staticmethod
    def estimate_entropy(histogram):
        """Calculate Shannon entropy from a 256-bin grayscale intensity histogram."""
        normalized = histogram / (histogram.sum() + 1e-07)
        return float(-np.sum(normalized * np.log2(normalized + 1e-07)))

    @staticmethod
    def estimate_skew(gray):
        """Estimate slight text skew (within +/-8 degrees) using Canny edges and Hough lines."""
        scale = min(1.0, 500.0 / max(gray.shape))
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
        edges = cv2.Canny(cv2.GaussianBlur(small, (3, 3), 0), 40, 120)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 360, threshold=60,
            minLineLength=max(30, small.shape[1] // 6), maxLineGap=8
        )
        if lines is None:
            return 0.0

        angles = []
        for x1, y1, x2, y2 in lines[:, 0]:
            angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if abs(angle) <= 8.0:
                angles.append(angle)
        if len(angles) < 6:
            return 0.0

        median = float(np.median(angles))
        reliable = [a for a in angles if abs(a - median) <= 2.0]
        if len(reliable) < 5:
            return 0.0

        angle = float(np.median(reliable))
        return 0.0 if abs(angle) < 0.5 else float(np.clip(angle, -8.0, 8.0))

    @staticmethod
    def analyze(img):
        """Analyze a BGR or grayscale image and return a populated ImageStats object."""
        stats = ImageStats()
        if img.ndim == 3:
            original_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            original_gray = img

        original_height, original_width = original_gray.shape
        analysis_scale = min(1.0, ImageAnalyzer.ANALYSIS_LONG_SIDE / max(original_height, original_width))
        gray = (
            cv2.resize(original_gray, None, fx=analysis_scale, fy=analysis_scale, interpolation=cv2.INTER_AREA)
            if analysis_scale < 1.0 else original_gray
        )
        height, width = gray.shape
        total_pixels = max(height * width, 1)

        stats.gray              = original_gray
        stats.height            = original_height
        stats.width             = original_width
        stats.cached_small_gray = gray

        stats.brightness = float(np.mean(gray))
        stats.contrast   = float(np.std(gray))
        stats.blur       = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        stats.entropy = ImageAnalyzer.estimate_entropy(histogram)

        percentile_5, percentile_95 = np.percentile(gray, [5, 95])
        stats.dynamic_range = float(percentile_95 - percentile_5)
        stats.dark_ratio    = float(np.count_nonzero(gray < 35)  / total_pixels)
        stats.bright_ratio  = float(np.count_nonzero(gray > 220) / total_pixels)

        edges = cv2.Canny(gray, 50, 150)
        stats.edge_density = float(np.count_nonzero(edges) / total_pixels)

        blurred           = cv2.GaussianBlur(gray, (3, 3), 0)
        noise_difference  = gray.astype(np.float32) - blurred.astype(np.float32)
        stats.noise_level = float(np.std(noise_difference))

        stats.low_light = stats.brightness < 65
        stats.noisy     = stats.noise_level > 12
        stats.blurry    = stats.blur < 80
        stats.high_res  = original_height > 3000 or original_width > 3000

        extreme_pixels = histogram[0:15].sum() + histogram[240:256].sum()
        extreme_ratio  = extreme_pixels / total_pixels
        stats.bw = (
            (stats.dynamic_range > 180 and stats.dark_ratio + stats.bright_ratio > 0.7)
            or (extreme_ratio > 0.85)
        )

        stats.reflective = stats.bright_ratio > 0.15 and stats.contrast > 65

        row_means = np.mean(gray, axis=1)
        stats.has_bright_label_band = float(np.max(row_means)) > 140

        bright_foreground = stats.bright_ratio > 0.10 and stats.contrast > 40

        if stats.high_res:
            stats.img_type = 'high_res'
        elif stats.brightness < 55 and stats.contrast > 25 and not stats.has_bright_label_band and not bright_foreground:
            stats.img_type = 'dark_marking'
        elif stats.bw or (bright_foreground and stats.contrast > 45):
            stats.img_type = 'bw'
        elif stats.blur > 450:
            stats.img_type = 'grainy'
        elif stats.noisy:
            stats.img_type = 'noisy'
        else:
            stats.img_type = 'standard'

        if stats.img_type in {'dark_marking', 'bw', 'high_res'} or stats.edge_density <= 0.003:
            stats.skew_angle = 0.0
        else:
            stats.skew_angle = ImageAnalyzer.estimate_skew(gray)

        return stats
