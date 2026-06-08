# Final Project: CUB-200 Image Classification

This project solves the course final task: classify bird images from the CUB-200 dataset.

## Task

The course project has two parts:

1. Traditional pattern recognition method: choose 10 classes from the 200-class dataset and classify provided `.pt` feature vectors.
2. Deep neural network method: train an image classifier from raw RGB images without pretrained weights.

## Current Notebook

Main notebook: `01_cub200_image_classification.ipynb`

The notebook includes:

- data loading for `data/train` and `data/val`;
- feature-vector loading from `.pt` files;
- a manually implemented Softmax Regression classifier for the 10-class traditional task;
- image classification with a PyTorch SE-ResNet-style CNN;
- data augmentation, batch normalization, label smoothing, Adam optimizer, and learning-rate scheduling.

Important correction: the notebook text originally describes task 1 as SVM, but the implemented model is Softmax Regression. The README uses the implementation as the source of truth.

## Data Layout

Data is not included in this repository. Place it under `03_final_project/data/`:

```text
data/
  train/
    class_name/
      image.jpg
      feature.pt
  val/
    class_name/
      image.jpg
      feature.pt
```

See `DATA.md` for the expected layout and dataset notes.

## Run

```bash
cd 03_final_project
jupyter notebook 01_cub200_image_classification.ipynb
```

The CNN part is designed for GPU training. CPU execution is possible but slow.

## Script Entrypoints

The notebook has been mirrored into reusable Python modules under `src/prml_project/`.

```bash
cd 03_final_project
python -m src.prml_project.train_softmax --data-root data --num-classes 10
python -m src.prml_project.train_cnn --data-root data --epochs 60 --batch-size 32
```

Main modules:

- `src/prml_project/data.py`: CUB-style folder loaders and `.pt` feature loaders.
- `src/prml_project/softmax_regression.py`: handwritten Softmax Regression with L-BFGS optimization.
- `src/prml_project/models.py`: SE-ResNet-style CNN.
- `src/prml_project/train_softmax.py`: task 1 training entrypoint.
- `src/prml_project/train_cnn.py`: task 2 training entrypoint.

## Report

The original course report is stored locally as `final_project_report.pdf`, but `.gitignore` excludes PDFs from public commits by default. Review it manually before changing that rule.
