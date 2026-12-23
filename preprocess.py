"""
preprocess.py — Adaptive OpenCV enhancement pipelines for complex OCR images.
"""

import cv2
import numpy as np

from analyzer import ImageAnalyzer
from config import (
    BORDER_SIZE,
    CLAHE_BW,
    CLAHE_LOW,
    CLAHE_MED,
    DARK_CLOSE_SCALE,
    DARK_DISTANT_SCALE,
    ENGRAVED_SCALE,
    KERNEL_15,
    KERNEL_17_5,
    KERNEL_19_7,
    KERNEL_21_5,
    KERNEL_31,
    SHARP_MED,
    TARGET_LONG_SIDE,
)


class AdaptivePreprocessor:
    """Routes each image through an optimized OpenCV enhancement pipeline based on ImageStats."""
    __slots__ = ()

    TARGET_LONG_SIDE   = TARGET_LONG_SIDE
    DARK_CLOSE_SCALE   = DARK_CLOSE_SCALE
    DARK_DISTANT_SCALE = DARK_DISTANT_SCALE
    ENGRAVED_SCALE     = ENGRAVED_SCALE
    BORDER_SIZE        = BORDER_SIZE

    @staticmethod
    def resize_with_limit(gray, desired_scale=1.0, max_long_side=2304):
        """Scale an image by desired_scale while capping its longest side at max_long_side."""
        height, width = gray.shape[:2]
        current_long_side = max(height, width)
        if current_long_side <= 0:
            return gray
        scale = min(desired_scale, max_long_side / current_long_side)
        if abs(scale - 1.0) < 0.01:
            return gray
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interpolation)

    @staticmethod
    def apply_border(gray, value=255):
        """Add constant padding around the image to prevent OCR clipping at edges."""
        return cv2.copyMakeBorder(
            gray,
            AdaptivePreprocessor.BORDER_SIZE, AdaptivePreprocessor.BORDER_SIZE,
            AdaptivePreprocessor.BORDER_SIZE, AdaptivePreprocessor.BORDER_SIZE,
            cv2.BORDER_CONSTANT, value=value,
        )

    @staticmethod
    def normalize_illumination(gray):
        """Flatten uneven lighting by dividing the image by a large morphological closing background."""
        background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, KERNEL_31)
        return cv2.divide(gray, background, scale=255)

    @staticmethod
    def calculate_plate_score(x, y, width, height, image_width, image_height):
        """Score a candidate bounding box based on centering, aspect ratio, and relative area."""
        if width <= 0 or height <= 0:
            return 0.0
        area_ratio   = (width * height) / max(image_width * image_height, 1)
        aspect_ratio = width / height
        if not 1.2 <= aspect_ratio <= 5.5 or not 0.015 <= area_ratio <= 0.45:
            return 0.0
        center_x, center_y = x + width / 2, y + height / 2

        distance_x = abs(center_x - image_width  / 2) / image_width
        distance_y = abs(center_y - image_height / 2) / image_height

        center_score = max(0.0, 1.0 - distance_x - distance_y)
        aspect_score = max(0.0, 1.0 - abs(aspect_ratio - 2.5) / 3.0)
        area_score   = min(area_ratio / 0.08, 1.0)
        return center_score * 0.35 + aspect_score * 0.30 + area_score * 0.35

    @staticmethod
    def _calculate_plate_score_finalfinal(x, y, width, height, image_width, image_height):
        """Variant plate scorer tuned for chassis markings (favors upper/mid-frame regions)."""
        if width <= 0 or height <= 0:
            return 0.0
        area_ratio = (width * height) / max(image_width * image_height, 1)
        aspect_ratio = width / height
        if not 1.2 <= aspect_ratio <= 5.5 or not 0.015 <= area_ratio <= 0.45:
            return 0.0
        center_x, center_y = x + width / 2, y + height / 2
        distance_x = abs(center_x - image_width / 2) / image_width

        if center_y < (0.65 * image_height):
            distance_y = 0.0
        else:
            distance_y = abs(center_y - image_height / 2) / image_height

        center_score = max(0.0, 1.0 - distance_x - distance_y)
        aspect_score = max(0.0, 1.0 - abs(aspect_ratio - 2.5) / 3.0)
        area_score = min(area_ratio / 0.08, 1.0)
        return center_score * 0.35 + aspect_score * 0.30 + area_score * 0.35

    @staticmethod
    def _find_dark_text_plate_fast_finalfinal(gray, cached_small):
        """Locate and crop a dark stamped chassis text plate using the cached downscaled image."""
        if cached_small is None:
            return None

        height, width = gray.shape
        small_height, small_width = cached_small.shape
        detection_scale = small_width / width

        enhanced = CLAHE_MED.apply(cached_small)
        blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, KERNEL_19_7)
        gradient = np.absolute(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3))
        maximum = float(gradient.max())
        if maximum <= 0:
            return None
        gradient = cv2.morphologyEx(np.uint8(255 * gradient / maximum), cv2.MORPH_CLOSE, KERNEL_21_5)
        _, binary = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        if cv2.__version__.startswith('3'):
            binary = cv2.morphologyEx(binary, KERNEL_17_5)
        else:
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, KERNEL_17_5)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box, best_score = None, 0.0

        for contour in contours:
            x, y, box_width, box_height = cv2.boundingRect(contour)
            candidate_region = cached_small[y:y+box_height, x:x+box_width]
            if candidate_region.size > 0 and np.mean(candidate_region) > 180:
                continue

            score = AdaptivePreprocessor._calculate_plate_score_finalfinal(
                x, y, box_width, box_height, small_width, small_height
            )
            if score > best_score:
                best_score, best_box = score, (x, y, box_width, box_height)

        if best_box is None or best_score < 0.45:
            return None

        x, y, box_width, box_height = best_box
        inverse_scale = 1.0 / detection_scale
        x1 = int(np.clip((x - int(box_width * 0.35)) * inverse_scale, 0, width - 1))
        y1 = int(np.clip((y - int(box_height * 0.60)) * inverse_scale, 0, height - 1))
        x2 = int(np.clip((x + box_width + int(box_width * 0.35)) * inverse_scale, 1, width))
        y2 = int(np.clip((y + box_height + int(box_height * 0.60)) * inverse_scale, 1, height))

        crop = gray[y1:y2, x1:x2]
        return crop if (crop.size > 0 and crop.shape[0] >= 30 and crop.shape[1] >= 60) else None

    @staticmethod
    def find_dark_text_plate(gray):
        """Fallback plate detector that downscales gray directly (when no cached image exists)."""
        height, width = gray.shape
        detection_scale = min(1.0, 900.0 / max(height, width))
        small = (
            cv2.resize(gray, None, fx=detection_scale, fy=detection_scale, interpolation=cv2.INTER_AREA)
            if detection_scale < 1.0 else gray
        )

        enhanced  = CLAHE_MED.apply(small)
        blackhat  = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, KERNEL_19_7)
        gradient  = np.absolute(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3))
        maximum   = float(gradient.max())
        if maximum <= 0:
            return None
        gradient  = cv2.morphologyEx(np.uint8(255 * gradient / maximum), cv2.MORPH_CLOSE, KERNEL_21_5)
        _, binary = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary    = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, KERNEL_17_5)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        small_height, small_width = small.shape
        best_box, best_score = None, 0.0

        for contour in contours:
            x, y, box_width, box_height = cv2.boundingRect(contour)
            score = AdaptivePreprocessor.calculate_plate_score(
                x, y, box_width, box_height, small_width, small_height
            )
            if score > best_score:
                best_score, best_box = score, (x, y, box_width, box_height)

        if best_box is None or best_score < 0.60:
            return None

        x, y, box_width, box_height = best_box
        inverse_scale = 1.0 / detection_scale
        x1 = int(np.clip((x - int(box_width  * 0.35)) * inverse_scale, 0, width  - 1))
        y1 = int(np.clip((y - int(box_height * 0.60)) * inverse_scale, 0, height - 1))
        x2 = int(np.clip((x + box_width  + int(box_width  * 0.35)) * inverse_scale, 1, width))
        y2 = int(np.clip((y + box_height + int(box_height * 0.60)) * inverse_scale, 1, height))

        crop = gray[y1:y2, x1:x2]
        return crop if (crop.size > 0 and crop.shape[0] >= 30 and crop.shape[1] >= 60) else None

    @staticmethod
    def _find_dark_text_plate_fast(gray, cached_small):
        """Fast plate detector reusing the precomputed small grayscale image from ImageAnalyzer."""
        if cached_small is None:
            return AdaptivePreprocessor.find_dark_text_plate(gray)

        height, width             = gray.shape
        small_height, small_width = cached_small.shape
        detection_scale           = small_width / width

        enhanced  = CLAHE_MED.apply(cached_small)
        blackhat  = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, KERNEL_19_7)
        gradient  = np.absolute(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3))
        maximum   = float(gradient.max())
        if maximum <= 0:
            return None
        gradient  = cv2.morphologyEx(np.uint8(255 * gradient / maximum), cv2.MORPH_CLOSE, KERNEL_21_5)
        _, binary = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary    = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, KERNEL_17_5)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_box, best_score = None, 0.0

        for contour in contours:
            x, y, box_width, box_height = cv2.boundingRect(contour)
            score = AdaptivePreprocessor.calculate_plate_score(
                x, y, box_width, box_height, small_width, small_height
            )
            if score > best_score:
                best_score, best_box = score, (x, y, box_width, box_height)

        if best_box is None or best_score < 0.60:
            return None

        x, y, box_width, box_height = best_box
        inverse_scale = 1.0 / detection_scale
        x1 = int(np.clip((x - int(box_width  * 0.35)) * inverse_scale, 0, width  - 1))
        y1 = int(np.clip((y - int(box_height * 0.60)) * inverse_scale, 0, height - 1))
        x2 = int(np.clip((x + box_width  + int(box_width  * 0.35)) * inverse_scale, 1, width))
        y2 = int(np.clip((y + box_height + int(box_height * 0.60)) * inverse_scale, 1, height))

        crop = gray[y1:y2, x1:x2]
        return crop if (crop.size > 0 and crop.shape[0] >= 30 and crop.shape[1] >= 60) else None

    @staticmethod
    def is_distant_marking(original_gray, plate):
        """Return True if the detected plate occupies less than 28% of the full image area."""
        if plate is None:
            return False
        return (plate.shape[0] * plate.shape[1]) / max(
            original_gray.shape[0] * original_gray.shape[1], 1
        ) < 0.28

    @staticmethod
    def process_dark_close(gray, stats):
        """Enhance close-up dark markings via blur, illumination flattening, and CLAHE."""
        gray = AdaptivePreprocessor.resize_with_limit(
            gray, desired_scale=AdaptivePreprocessor.DARK_CLOSE_SCALE, max_long_side=2304
        )
        return AdaptivePreprocessor.apply_border(
            CLAHE_MED.apply(
                AdaptivePreprocessor.normalize_illumination(cv2.GaussianBlur(gray, (3, 3), 0))
            )
        )

    @staticmethod
    def process_dark_distant(plate, stats):
        """Enhance small/distant cropped dark plates using bilateral denoising, upscaling, and unsharp masking."""
        plate_long_side = max(plate.shape[:2])
        if plate_long_side < 300:
            pre_scale = 300.0 / plate_long_side
            plate = cv2.resize(plate, None, fx=pre_scale, fy=pre_scale, interpolation=cv2.INTER_CUBIC)

        denoised_small = cv2.bilateralFilter(plate, 5, 25, 25)
        resized        = AdaptivePreprocessor.resize_with_limit(
            denoised_small, desired_scale=AdaptivePreprocessor.DARK_DISTANT_SCALE, max_long_side=1600
        )
        normalized = CLAHE_MED.apply(AdaptivePreprocessor.normalize_illumination(resized))
        return AdaptivePreprocessor.apply_border(
            cv2.addWeighted(normalized, 1.25, cv2.GaussianBlur(normalized, (0, 0), 0.8), -0.25, 0)
        )

    @staticmethod
    def process_engraved_metal(gray, stats):
        """Enhance shallow engraved metal text using bilateral denoising and blackhat boosting."""
        gray     = AdaptivePreprocessor.resize_with_limit(
            gray, desired_scale=AdaptivePreprocessor.ENGRAVED_SCALE, max_long_side=2304
        )
        denoised = cv2.bilateralFilter(gray, 5, 30, 30)
        blackhat = cv2.morphologyEx(denoised, cv2.MORPH_BLACKHAT, KERNEL_15)
        return AdaptivePreprocessor.apply_border(
            CLAHE_LOW.apply(cv2.addWeighted(denoised, 0.65, blackhat, 1.8, 0))
        )

    @staticmethod
    def process_high_res(gray, stats):
        """Downscale very large images to 1536 px max side with mild CLAHE for fast inference."""
        resized = AdaptivePreprocessor.resize_with_limit(
            gray, desired_scale=1.0, max_long_side=1536
        )
        return AdaptivePreprocessor.apply_border(CLAHE_LOW.apply(resized))

    @staticmethod
    def process_bw(gray, stats):
        """Enhance high-contrast black-and-white images with bilateral smoothing, CLAHE, and sharpening."""
        denoised      = cv2.bilateralFilter(gray, 5, 45, 45)
        desired_scale = 2.0 if max(gray.shape) < 2000 else 1.0
        resized       = AdaptivePreprocessor.resize_with_limit(
            denoised, desired_scale=desired_scale, max_long_side=2304
        )
        enhanced  = CLAHE_BW.apply(resized)
        sharpened = cv2.filter2D(enhanced, -1, SHARP_MED)
        return AdaptivePreprocessor.apply_border(sharpened)

    @staticmethod
    def process_grainy(gray, stats):
        """Reduce grain with median filtering before sharpening and CLAHE."""
        resized   = AdaptivePreprocessor.resize_with_limit(gray, desired_scale=1.75, max_long_side=2304)
        denoised  = cv2.medianBlur(resized, 3)
        sharpened = cv2.filter2D(denoised, -1, SHARP_MED)
        return AdaptivePreprocessor.apply_border(CLAHE_MED.apply(sharpened))

    @staticmethod
    def process_noisy(gray, stats):
        """Suppress sensor noise with bilateral filtering before upscaling and sharpening."""
        denoised_small = cv2.bilateralFilter(gray, 5, 35, 35)
        resized        = AdaptivePreprocessor.resize_with_limit(
            denoised_small, desired_scale=1.75, max_long_side=2304
        )
        sharpened = cv2.filter2D(resized, -1, SHARP_MED)
        return AdaptivePreprocessor.apply_border(CLAHE_MED.apply(sharpened))

    @staticmethod
    def process_standard(gray, stats):
        """Default enhancement pipeline: moderate upscale, light CLAHE, and sharpening."""
        desired_scale = 1.5 if max(gray.shape) < 1500 else 1.0
        resized = AdaptivePreprocessor.resize_with_limit(
            gray, desired_scale=desired_scale, max_long_side=2304
        )
        enhanced = CLAHE_LOW.apply(resized)
        sharpened = cv2.filter2D(enhanced, -1, SHARP_MED)
        return AdaptivePreprocessor.apply_border(sharpened)

    @staticmethod
    def is_engraved_metal(stats):
        """Heuristic to detect bright, high-contrast, edge-dense engraved metal surfaces."""
        return stats.brightness > 95 and stats.contrast > 55 and stats.edge_density > 0.02

    @staticmethod
    def preprocess(img):
        """Analyze, route, enhance, deskew (if needed), and convert the image back to 3-channel BGR."""
        stats = ImageAnalyzer.analyze(img)
        gray  = stats.gray

        if stats.img_type == 'dark_marking':
            chassis_plate = AdaptivePreprocessor._find_dark_text_plate_fast_finalfinal(gray, stats.cached_small_gray)
            if chassis_plate is not None:
                if AdaptivePreprocessor.is_distant_marking(gray, chassis_plate):
                    processed = AdaptivePreprocessor.process_dark_distant(chassis_plate, stats)
                    stats.img_type = 'dark_stamped_chassis'
                else:
                    processed = AdaptivePreprocessor.process_dark_close(gray, stats)
                    stats.img_type = 'dark_close'
            else:
                plate = AdaptivePreprocessor._find_dark_text_plate_fast(gray, stats.cached_small_gray)
                if plate is not None and AdaptivePreprocessor.is_distant_marking(gray, plate):
                    processed      = AdaptivePreprocessor.process_dark_distant(plate, stats)
                    stats.img_type = 'dark_distant'
                else:
                    processed      = AdaptivePreprocessor.process_dark_close(gray, stats)
                    stats.img_type = 'dark_close'
        elif stats.img_type != 'high_res' and AdaptivePreprocessor.is_engraved_metal(stats):
            processed      = AdaptivePreprocessor.process_engraved_metal(gray, stats)
            stats.img_type = 'engraved_metal'
        else:
            pipelines = {
                'high_res': AdaptivePreprocessor.process_high_res,
                'bw':       AdaptivePreprocessor.process_bw,
                'grainy':   AdaptivePreprocessor.process_grainy,
                'noisy':    AdaptivePreprocessor.process_noisy,
                'standard': AdaptivePreprocessor.process_standard,
            }
            processed = pipelines.get(stats.img_type, AdaptivePreprocessor.process_standard)(gray, stats)

        if (
            stats.img_type not in {'dark_close', 'dark_distant', 'dark_stamped_chassis', 'engraved_metal', 'bw', 'high_res'}
            and 0.5 < abs(stats.skew_angle) <= 8.0
        ):
            height, width = processed.shape
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), stats.skew_angle, 1.0)
            processed = cv2.warpAffine(
                processed, matrix, (width, height),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=255,
            )

        return cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR), stats
