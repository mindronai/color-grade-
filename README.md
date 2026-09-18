# color-grade-

A Python-based image inference project for predicting diamond color grades from image input. The repository contains a trained-model inference workflow that extracts visual features from images, averages them across a selected group, and predicts a final grade using a pre-trained pipeline.

## Overview

This project is designed for a grade classification workflow where:

- Users provide one or more image paths
- The script extracts color and texture features from each image
- Features are aggregated across the selected image set
- A trained model predicts the most likely grade group and final grade
- Results are exported to an Excel file for review

The main logic is implemented in `newtest.py` and the project is organized around a model directory and image-based inference.

## Features

- Image feature extraction using OpenCV and NumPy
- Color-prediction pipeline based on grading logic and thresholds
- Grouped grade prediction (`DE`, `FG`, `HI`, `JK`, `LM`, `NO`)
- Stage-2 binary grade refinement within each group
- Averaging multiple image features before final prediction
- Excel export for results tracking
- Interactive terminal input for image paths and prediction groups

## Repository structure

```text
.
├── README.md
├── newtest.py
├── code/
│   └── newtest.py
├── .gitignore
└── model/   # expected local model directory
```

## Requirements

The project uses Python and requires the following packages:

- Python 3.9+
- OpenCV (`cv2`)
- NumPy
- pandas
- scikit-learn
- joblib
- openpyxl (for Excel writing)

Install dependencies with:

```bash
pip install opencv-python numpy pandas scikit-learn joblib openpyxl
```

## Setup

1. Clone the repository.
2. Ensure the model artifacts exist in your local model folder.
3. Update the paths in `newtest.py` to point to your model directory and output Excel file.

Example configuration in the script:

```python
MODEL_DIR = r"D:\S Vinod\model"
OUTPUT_EXCEL = r"D:\S Vinod\inference_v15_results.xlsx"
```

The expected model files include:

- `scaler.joblib`
- `merged_model.joblib`
- `binary_splitter_models.joblib`
- `feature_columns.txt`
- optionally:
  - `binary_calibrated.joblib`
  - `binary_threshold_overrides.joblib`
  - `poly_groups.joblib`

## Usage

Run the script:

```bash
python newtest.py
```

The script will prompt you for:

1. Image count
2. Image file paths
3. Prediction group processing
4. Optional repeated predictions

It then:

- reads the provided images,
- extracts grading features,
- averages them,
- predicts the final grade,
- writes the results to Excel.

## What the script does

At a high level, `newtest.py` performs the following:

- detects the stone/background region in each image,
- computes color and luminance statistics,
- filters noise and impurities,
- extracts features such as LAB/HSV statistics, texture, and YI gradients,
- aggregates across multiple images,
- uses trained machine learning models for group and grade prediction,
- exports one output row per prediction group.

## Output

The program writes results to an Excel file, such as:

```text
D:\S Vinod\inference_v15_results.xlsx
```

Each row includes information such as:

- group number
- image count requested
- image files used
- true grade from folder name (if available)
- predicted grade
- predicted group
- confidence values
- merged probabilities

## Notes

- This is an inference-focused project; the actual trained model assets must be available locally.
- The script contains hardcoded Windows paths by default and may need to be adapted to your environment.
- The logic is fairly specialized to the grading pipeline and is tuned for a specific image-processing model pipeline.

## License

No explicit license file is included in the repository yet.

## Development status

This repository appears to be a work-in-progress or specialized research/inference project and is currently focused on grading pipeline execution rather than a generic application template.

---

If you want, I can also generate a more polished README tailored to:

- a public GitHub project,
- a technical research repo,
- or a production-ready project page with badges and screenshots.
