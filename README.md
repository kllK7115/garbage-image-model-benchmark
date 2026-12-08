# Garbage Image Model Benchmark

**Project by Khalid**

A computer vision portfolio project comparing three ways to classify waste images into cardboard, glass, metal, paper, plastic, and trash.

![Reported validation accuracy on a 0–100% scale: HOG + SVM 68%, custom CNN 84%, MobileNetV2 91%](results/validation_accuracy.svg)

## What the benchmark found

| Model | Approach | Reported validation accuracy | Gain over baseline |
| --- | --- | ---: | ---: |
| HOG + SVM | Hand-engineered image gradients and a support vector machine | 68% | — |
| Custom CNN | Three convolution and pooling blocks, trained from scratch | 84% | +16 percentage points |
| MobileNetV2 | ImageNet transfer learning with fine-tuning | **91%** | **+23 percentage points** |

MobileNetV2 led the custom CNN by 7 percentage points. The class counts reported in the source include 137 trash images and 594 paper images. Overall accuracy can obscure mistakes on the smaller class, so a repeat benchmark should report per-class recall and macro F1 alongside accuracy.

## Experiment setup

The academic benchmark used 2,527 images from a public garbage classification dataset. It described a training and validation split, resizing to 224 × 224, normalization, and training augmentation with rotation, flips, brightness adjustments, and zoom. The CNN ran for 30 epochs and MobileNetV2 for 20, using Adam with a learning rate of 0.0001 and batch size 32.

## Evaluate a new run

The repository adds a standalone evaluator for exported predictions. Use Python 3 and a CSV with the columns `actual,predicted`. Include all six classes in the actual labels.

```bash
python evaluate.py predictions.csv
```

The evaluator returns accuracy, macro F1, per-class precision, recall, F1 and support, and a confusion matrix with actual labels as rows. Use the same held-out images across models. Fit preprocessing and tune models on training and validation data, then keep a separate test set for final comparison.

## Result provenance

The accuracy values were transcribed from the academic presentation supplied as source material for this portfolio project. The [results CSV](results/reported_accuracy.csv) and chart present those reported validation scores. The original training scripts, split indices, and row-level predictions were unavailable, so the reported scores have not been independently reproduced. The repository contains the evaluation tool and benchmark write-up.

## Technical references

- [MobileNetV2 architecture](https://openaccess.thecvf.com/content_cvpr_2018/html/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.html)
- [HOG features in scikit-image](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html)
