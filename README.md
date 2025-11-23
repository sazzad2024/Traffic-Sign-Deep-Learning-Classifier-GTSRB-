# 🚸 German Traffic Sign Recognition using Transfer Learning

## 📌 Project Overview
This project builds a robust Deep Learning model to classify traffic signs from the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset. The model is capable of recognizing **43 different classes** of traffic signs with high accuracy.

## 🧠 Methodology
We utilize **Transfer Learning** to leverage the power of pre-trained models, specifically **MobileNetV2**.

1.  **Base Model**: **MobileNetV2** (pre-trained on ImageNet) is used as a feature extractor. It is chosen for its lightweight architecture and efficiency.
2.  **Custom Head**: A custom classification head (Dense layers + Dropout) is added on top of the base model to classify the extracted features into the 43 traffic sign categories.
3.  **Two-Stage Training**:
    *   **Feature Extraction**: The base model is frozen, and only the top layers are trained to adapt to the new dataset.
    *   **Fine-Tuning**: The base model is unfrozen, and the entire network is retrained with a very low learning rate to refine the weights.

## 📂 Dataset
*   **Name**: German Traffic Sign Recognition Benchmark (GTSRB)
*   **Source**: [Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
*   **Input Shape**: 64x64 pixels (RGB)
*   **Classes**: 43

## 🛠️ Prerequisites
To run this project, you need the following libraries:
*   Python 3.x
*   TensorFlow / Keras
*   Pandas
*   NumPy
*   Matplotlib
*   Kaggle API (for downloading the dataset)

## 🚀 Workflow
1.  **Setup**: Install dependencies and configure the Kaggle API.
2.  **Data Prep**: Download and unzip the GTSRB dataset. Create training and validation datasets with image resizing (64x64).
3.  **Model Building**: Construct the model using MobileNetV2 as the base and add the custom classification head.
4.  **Training**:
    *   **Phase 1**: Train for 8 epochs with the base model frozen.
    *   **Phase 2**: Fine-tune for 6 epochs with the base model unfrozen and a lower learning rate (3e-4).
5.  **Evaluation**: Visualize accuracy and loss curves.
6.  **Saving**: Save the trained model as `gtsrb_classifier.h5`.

## 📊 Results
The model achieves high accuracy on the validation set, demonstrating effective transfer learning and fine-tuning strategies.
*   **Validation Accuracy**: ~97% (after fine-tuning)
*   **Validation Loss**: ~0.11

## 💻 Usage
1.  Ensure you have your `kaggle.json` API token ready.
2.  Open the `GTSRB_DLP.ipynb` notebook.
3.  Run the cells sequentially to download data, train the model, and view results.
