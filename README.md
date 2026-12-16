# Lung Segmentation in Chest CT Images

MSCS821 Image Processing and Pattern Recognition, research project.

This system segments the lungs in chest CT slices and compares four pattern recognition methods on the same pipeline:

- **Otsu:** threshold baseline.
- **k-means:** clustering.
- **SVM:** support vector machine.
- **U-Net:** a convolutional neural network.

## Project structure

```
lung_project/
├── preprocessing.py    # filtering (median), enhancement (windowing, CLAHE), geometric transform (resize)
├── features.py         # intensity, texture (LBP), edges (Sobel)
├── models.py           # Otsu, k-means, SVM
├── unet.py             # U-Net (CNN, deep features)
├── postprocessing.py   # border removal, keep the two lungs, fill holes
├── evaluate.py         # accuracy, precision, recall, F1-score
├── main.py             # trains and evaluates all four methods
├── app.py              # live demo (Streamlit)
├── requirements.txt
├── outputs/            # trained models, results and figures
└── data/               # dataset (download separately, see Setup)
    ├── 2d_images/
    └── 2d_masks/
```

## Setup

1. Install Python 3.9 or newer.
2. Install the libraries:

   ```
   pip install -r requirements.txt
   ```

3. Download the dataset *Finding and Measuring Lungs in CT Data* from Kaggle:
   https://www.kaggle.com/datasets/kmader/finding-lungs-in-ct-data
4. Unzip `2d_images.zip` and `2d_masks.zip` into the `data/` folder. You should end up with `data/2d_images/*.tif` and `data/2d_masks/*.tif`.

## Execution

### Run the live demo

The trained models are already included in `outputs/`, so the demo can run straight away:

```
streamlit run app.py
```

The demo opens in the browser at `http://localhost:8501`. Then:

1. Choose an example slice or upload a CT slice.
2. Select the methods to compare.
3. The demo shows each method's lung mask. When an expert mask is available, it also shows accuracy, precision, recall and F1-score.

### Train and evaluate (optional)

```
python main.py
```

This takes about 10 minutes on a laptop CPU. It does the following:

1. Splits the 267 slices into training (160), validation (53) and test (54) sets.
2. Trains the SVM and the U-Net.
3. Evaluates all four methods on the test set and prints accuracy, precision, recall and F1-score.

It saves the following files in `outputs/`:

| File | Content |
|---|---|
| `results.csv`, `results.json` | Accuracy, precision, recall and F1-score of each method |
| `svm_model.joblib`, `unet_model.keras` | The trained models |
| `features.png`, `comparison.png`, `f1_boxplot.png` | Figures |
