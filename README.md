# Plant Disease Detection

CNN-based plant disease classifier using MobileNetV2 transfer learning on the PlantVillage dataset.

## Overview
Classifies leaf images into 38 disease/healthy categories across multiple crop species (apple, corn, grape, tomato, and more). Built as a 2-phase transfer learning pipeline: frozen base training followed by fine-tuning.

## Results
- **Test accuracy: 98.7%**
- Validation accuracy after phase 1 (frozen base, 3 epochs): 93.9%
- Validation accuracy after phase 2 (fine-tuning, 10 epochs): up to 98.4%
- Per-class precision/recall of 0.95–1.00 across most disease categories

## Approach
- **Dataset:** PlantVillage (54,305 images, 38 classes)
- **Model:** MobileNetV2 (ImageNet pretrained), transfer learning
- **Training:** 2-phase — frozen base training, then fine-tuning with reduced learning rate
- **Techniques:** data augmentation, dropout, early stopping, learning rate reduction on plateau
- **Evaluation:** classification report (precision/recall/F1), confusion matrix

## Tools
Python, TensorFlow/Keras, MobileNetV2, scikit-learn, Google Colab (Tesla T4 GPU)

## How to run
1. Open the notebook in Google Colab
2. Download the PlantVillage dataset via Kaggle API (requires `kaggle.json`)
3. Run cells sequentially — dataset splitting, model build, phase 1 training, phase 2 fine-tuning, evaluation
