# intel-scene-classification

Classifying natural-scene photos into six classes (**buildings, forest, glacier, mountain, sea, street**) and comparing transfer learning with CNNs built from scratch, using TensorFlow/Keras.

## Results

Scores on the 3,000-image test set:

| Model | Test accuracy | Macro F1 | Parameters | Fit |
|---|---|---|---|---|
| Scratch CNN v1 (baseline) | 80.13% | 0.8018 | 12.94 M | Overfitting |
| Scratch CNN v2 (improved) | 86.40% | 0.8660 | 1.24 M | Good fit |
| **EfficientNetV2B0 (fine-tuned)** | **93.97%** | **0.9409** | 6.25 M | Good fit |

EfficientNetV2B0 and CNN v2 are evaluated with horizontal-flip test-time augmentation (TTA); CNN v1 is not.

**Takeaways**
- Transfer learning gave the best result by a wide margin.
- The improved CNN scored about 6 points higher than the baseline with about a tenth of the parameters.
- With EfficientNetV2B0, glacier and mountain had the lowest F1-scores (about 0.89).

## Dataset

[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) on Kaggle. Images are mostly 150×150 RGB and are resized to 224×224.

| Split | Source | Images |
|---|---|---|
| Training | 80% of `seg_train` | 11,228 |
| Validation | 20% of `seg_train` | 2,806 |
| Test | `seg_test` | 3,000 |

## Approach

**Augmentation:** random flip, rotation, zoom, contrast and translation (EfficientNet and CNN v2).

**EfficientNetV2B0**
1. Train a new classification head with the ImageNet backbone frozen.
2. Fine-tune the top 80 layers at a learning rate of 1e-5, keeping BatchNorm layers frozen.

**CNN v1:** three Conv + MaxPooling blocks and a dense layer, with no regularization.

**CNN v2:** four double-convolution blocks with BatchNorm and Dropout, global average pooling, weight decay and label smoothing.

## Getting started

The notebook was written for Google Colab with a GPU runtime (data paths start with `/content`).

1. Clone the repo and open `Data_Science_Project_V1_5.ipynb` in Colab.
2. Create your own API token in your Kaggle account settings.
3. Add it as a Colab secret named `KAGGLE_API_TOKEN` and load it in the download cell:
   ```python
   import os
   from google.colab import userdata
   os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")
   ```
4. Run all cells.

**Main libraries:** TensorFlow/Keras, NumPy, pandas, Matplotlib, seaborn, scikit-learn, Pillow, Kaggle CLI.

## Author

[Your Name] · [LinkedIn] · [GitHub]
