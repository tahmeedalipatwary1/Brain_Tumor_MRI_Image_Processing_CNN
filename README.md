# Brain Tumor MRI Image Processing & CNN Classification

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tahmeedalipatwary1/Brain_Tumor_MRI_Image_Processing_CNN/blob/main/Brain_Tumor_MRI_Image_Processing_CNN.ipynb)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)

An end-to-end medical image processing and deep learning pipeline for **4-class Brain Tumor MRI classification** (`glioma`, `meningioma`, `notumor`, `pituitary`), combining classical computer vision preprocessing, transfer learning with **DenseNet121**, and **Grad-CAM** explainability.

---

## Key Features

1. **Automated Dataset Setup**
   - Downloads the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (`masoudnickparvar/brain-tumor-mri-dataset`) via the Kaggle API.
   - Supports **Colab Secrets** (`KAGGLE_USERNAME`, `KAGGLE_KEY`) or interactive `kaggle.json` upload (no hardcoded credentials).

2. **Medical Image Processing Pipeline (`OpenCV`)**
   - **Contour-based ROI Cropping:** Isolates the brain/skull region using Gaussian blur, binary thresholding, morphological erosion/dilation, and largest-contour bounding-box cropping (with a `min_size=20` guard).
   - **Bilateral Denoising:** Smooths acquisition noise while preserving tumor and anatomical edges (`d=5`, `sigmaColor=50`, `sigmaSpace=50`).
   - **CLAHE Enhancement:** Enhances local tissue contrast (`clipLimit=2.0`, `tileGridSize=(8, 8)`) and resizes scans to `224 × 224`.
   - **One-Time Disk Caching:** Caches preprocessed images under `/content/processed/` so training does not repeat OpenCV filtering on every epoch.

3. **Deep Learning Model (`DenseNet121`)**
   - Uses an **85/15 stratified train/validation split** (`SEED = 42`) from `Training/`, keeping `Testing/` strictly as a hold-out test set.
   - Applies medical-safe geometric augmentations (`RandomHorizontalFlip`, `RandomRotation(10)`) and ImageNet normalization.
   - Fine-tunes pretrained **DenseNet121** (`Dropout(0.3)` + 4-class linear head) with `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), `CrossEntropyLoss`, and PyTorch Automatic Mixed Precision (`AMP`).

4. **Evaluation & Explainable AI (`Grad-CAM`)**
   - Computes per-class precision, recall, F1-score (`classification_report`), and plots the test-set **Confusion Matrix**.
   - Generates **Grad-CAM** attention overlays by hooking `model.features.denseblock4` (with clean forward/backward hook removal) to highlight tumor regions driving model predictions.

---

## Repository Structure

```text
Brain_Tumor_MRI_Image_Processing_CNN/
├── Brain_Tumor_MRI_Image_Processing_CNN.ipynb   # Complete Colab-ready notebook
└── README.md                                    # Project documentation
```

---

## How to Run (Google Colab)

1. Click the **Open In Colab** badge above (or upload `Brain_Tumor_MRI_Image_Processing_CNN.ipynb` to Google Colab).
2. Enable GPU acceleration: **Runtime → Change runtime type → T4 GPU → Save**.
3. Provide your Kaggle API credentials in one of two ways:
   - **Recommended:** Add `KAGGLE_USERNAME` and `KAGGLE_KEY` in **Colab Secrets** (key icon in the left sidebar).
   - **Alternative:** Run Step 1 and upload your `kaggle.json` file when prompted.
4. Run **Runtime → Run all**.

---

## Tech Stack

- **Deep Learning:** PyTorch, Torchvision (`DenseNet121`), Mixed Precision (`torch.amp`)
- **Image Processing:** OpenCV (`cv2`), CLAHE, Bilateral Filter, Contour ROI Extraction
- **Evaluation & Visualization:** scikit-learn, Matplotlib, tqdm
