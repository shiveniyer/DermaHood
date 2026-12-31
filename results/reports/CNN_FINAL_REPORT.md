# DermaHood — Final CNN Research Report

**Model:** MobileNetV2 with transfer learning and fine-tuning  
**Framework:** TensorFlow / Keras  
**Dataset:** ISIC 2018 Task 3  
**Task:** Binary classification of melanoma (MEL) and melanocytic nevi (NV)

## 1. Objective

The objective was to develop and evaluate a convolutional neural network (CNN) capable of classifying skin lesion images as melanoma (MEL) or melanocytic nevi (NV). This software experiment is one part of the larger DermaHood project, which explores standardized smartphone skin imaging.

## 2. Dataset

The model used the ISIC 2018 Task 3 training dataset.

- Total MEL/NV images: 7,818
- Melanoma images: 1,113
- Nevus images: 6,705

The dataset was divided by lesion ID to reduce the possibility of images from the same lesion appearing in multiple subsets.

| Split | Images | Melanoma | Nevus |
|---|---:|---:|---:|
| Training | 5,474 | 779 | 4,695 |
| Validation | 1,172 | 167 | 1,005 |
| Testing | 1,172 | 167 | 1,005 |

All lesion-overlap checks passed.

## 3. Model Architecture

The project used MobileNetV2 with ImageNet pretrained weights.

The classification model included:
- MobileNetV2 feature extraction
- Global Average Pooling
- Dropout (0.3)
- Dense output layer with sigmoid activation

Transfer learning was used instead of training the entire network from scratch.

## 4. Image Preprocessing

Images were:
1. Loaded as RGB images.
2. Resized with padding to 224 × 224 pixels.
3. Converted to floating-point values.
4. Processed using MobileNetV2 preprocessing.

## 5. Training and Fine-Tuning

The initial model was trained using:
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Binary cross-entropy
- Batch size: 32
- Maximum epochs: 8
- Class weighting to address class imbalance

The model was then fine-tuned by unfreezing the final portion of the MobileNetV2 base model. A lower learning rate of 0.00001 was used, and batch normalization layers remained frozen.

The best fine-tuned validation checkpoint was restored from epoch 3.

## 6. Final Test Results

The fine-tuned model was evaluated on the held-out test set of 1,172 images.

| Metric | Result |
|---|---:|
| Accuracy | 84.90% |
| Precision | 48.20% |
| Recall | 80.24% |
| Specificity | 85.67% |
| F1 Score | 60.22% |
| ROC-AUC | 90.77% |

### Confusion Matrix

| | Predicted NV | Predicted MEL |
|---|---:|---:|
| Actual NV | 861 | 144 |
| Actual MEL | 33 | 134 |

## 7. Baseline Comparison

Fine-tuning produced modest improvements compared with the original baseline model.

- Accuracy increased from 84.47% to 84.90%.
- Recall increased from 77.25% to 80.24%.
- F1 score increased from 58.64% to 60.22%.
- ROC-AUC increased from 89.83% to 90.77%.
- Specificity remained 85.67%.

These results suggest that fine-tuning improved several evaluation metrics on this dataset.

## 8. Example Prediction

The prediction script was tested using an image from the dataset.

**Image:** ISIC_0024306.jpg  
**Predicted class:** NV  
**Melanoma model score:** 0.0113  
**Classification threshold:** 0.50

The dataset metadata identified this image as NV, matching the model prediction. This single example does not establish overall model reliability.

## 9. Limitations

This experiment has several limitations:

- The dataset contains more nevus images than melanoma images.
- The model was evaluated using images from ISIC 2018, not images captured using the DermaHood optical hood.
- The optical hood's effect on classification accuracy has not yet been experimentally established.
- The model has not undergone clinical validation.
- Dataset performance may not generalize to different cameras, lighting conditions, or real-world populations.

The model is a research demonstration and is not a medical diagnostic system. It must not be used to diagnose skin conditions or make medical decisions.

## 10. Conclusion

A MobileNetV2-based CNN was successfully developed, trained, fine-tuned, and evaluated for binary classification of melanoma and melanocytic nevi using the ISIC 2018 dataset.

The final model achieved 84.90% test accuracy and a ROC-AUC of 90.77%. Fine-tuning resulted in modest improvements across several metrics.

This completes the software classification portion of the DermaHood project. Future work should investigate whether standardized imaging from the proposed optical hood improves image consistency and model performance.

## 11. Reproducibility

Important project files include:

- `src/prepare_metadata.py`
- `src/split_dataset.py`
- `src/data_loader.py`
- `src/train_model.py`
- `src/finetune_model.py`
- `src/evaluate_finetuned.py`
- `src/predict.py`
- `models/dermahood_mobilenetv2_finetuned.keras`
- `results/reports/finetuned_test_metrics.txt`
- `results/reports/finetuned_test_predictions.csv`
- `results/figures/`

