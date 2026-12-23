# Akshara (अक्षर)

A hybrid AI + Computer Vision OCR pipeline powered by **PaddleOCR** and **OpenCV**, tuned for sub-second recognition on complex images (low-light, engraved metal, stamped chassis, noisy, high-res, and black-and-white) with **RTX 3050-class GPUs**.

## Project Structure

```text
akshara/
├── main.py             # Entry point & PySide6 GUI window
├── config.py           # Paddle env flags, constants & OpenCV kernels
├── analyzer.py         # ImageStats, Profiler & ImageAnalyzer
├── preprocess.py       # AdaptivePreprocessor enhancement pipelines
├── ocr_engine.py       # AsyncEngineWorker (GPU) & rotation fallback
├── postprocess.py      # OCRParser & FileManager
├── requirements.txt    # Python dependencies
├── .gitignore          # Git ignore rules
└── README.md           # Documentation
```

## Version Preferences & Requirements

* **Python:** `>= 3.9`
* **`paddleocr`:** `>= 3.0.0` (uses the 3.x API and `PP-OCRv6`)
* **`paddlepaddle-gpu`:** `>= 3.0.0` (install the wheel matching your system's CUDA/cuDNN version)
* **`paddlex`:** Installed automatically alongside `paddleocr` (matched to its minor version)
* **`opencv-python`:** `>= 4.8.0` (`4.x` release)
* **`numpy`:** `>= 1.26.0` (`1.26.x` or `2.x`)
* **`PySide6`:** `>= 6.5.0` (`6.x` release)

### Hardware Notes
* **NVIDIA CUDA & cuDNN:** Required by `paddlepaddle-gpu` for GPU acceleration (`gpu:0`). Without CUDA, it falls back to CPU/MKLDNN.

## Setup

1. Install CUDA-compatible `paddlepaddle-gpu` matching your CUDA/cuDNN version.
2. Install remaining dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Add your Qt Designer `ui_form.py` (with `upload`, `process`, and `textBrowser` widgets) to the project root if using the GUI layout.
4. Run the app:
   ```bash
   python main.py
   ```
