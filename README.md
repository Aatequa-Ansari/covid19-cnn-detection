# COVID-19 Chest X-ray Classification System

A deep learning-based web application for detecting and classifying chest X-ray images into three categories:
- **COVID-19**
- **Normal**
- **Viral Pneumonia**

The project uses a **Convolutional Neural Network (CNN)** and is deployed using **Streamlit** for an interactive user experience.

---

## 1. Project Overview

This project aims to support medical image analysis by assisting healthcare professionals in identifying potential abnormalities from chest X-ray scans. The model is trained to classify images into:

- **Covid**
- **Normal**
- **Viral Pneumonia**

Although the system can provide useful predictions, it is intended for **research and educational purposes** and should not replace professional medical diagnosis.

---

## 2. Features

- Upload and analyze chest X-ray images
- Real-time prediction output
- Confidence score for each prediction
- Lightweight and easy-to-run web interface
- Built with popular Python ML libraries

---

## 3. Technologies Used

- **Python**
- **TensorFlow / Keras**
- **Streamlit**
- **NumPy**
- **Pillow (PIL)**
- **Jupyter Notebook** (for experimentation and model exploration)

---

## 4. Project Structure

```text
CNN_Mini_Project/
│
├── app.py                    # Streamlit web application
├── test_model.py             # Script to verify model loading
├── covid_weights.weights.h5  # Saved model weights
├── requirements.txt          # Python dependencies
├── Aatequa_Ansari_Mini__project.ipynb  # Notebook for project work
└── README.md                 # Project documentation
```

---

## 5. Model Architecture

The application uses a CNN model with the following structure:

- Input layer: `(224, 224, 3)`
- Convolutional layer + ReLU activation
- MaxPooling layer
- Flatten layer
- Dense layer
- Dropout layer
- Output layer with 3 classes using softmax activation

The model weights are loaded from:
- `covid_weights.weights.h5`

---

## 6. Installation

### Prerequisites

Make sure you have Python installed.

### Setup Instructions

1. Clone the project repository
2. Navigate to the project folder
3. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 7. Running the Application

Start the Streamlit web app using:

```bash
streamlit run app.py
```

After running the command, the app will open in your browser (or provide a local URL in the terminal).

---

## 8. Usage Guide

1. Open the app in your browser.
2. Upload a chest X-ray image in `jpg`, `jpeg`, or `png` format.
3. The app will display the uploaded image.
4. The model predicts the class and shows the confidence percentage.

---

## 9. Example Workflow

```text
Upload X-ray image
        ↓
Image preprocessing
        ↓
Model prediction
        ↓
Output: Covid / Normal / Viral Pneumonia
        ↓
Confidence score displayed to user
```

---

## 10. Model Evaluation Notes

The current system provides classification predictions based on the trained CNN model. For improved medical reliability, future work should include:

- Larger and more diverse datasets
- Proper validation and test splits
- Performance metrics such as accuracy, precision, recall, and F1-score
- Expert-reviewed medical validation

---

## 11. Limitations

- The model is trained on a limited dataset and may not generalize perfectly to all real-world cases.
- Image quality, resolution, and scanning variation can affect predictions.
- This tool should be used as a support system, not a standalone medical decision-maker.

---

## 12. Future Improvements

- Add a user-friendly result explanation panel
- Improve model accuracy with transfer learning
- Support batch image uploads
- Add visualization of model attention regions
- Deploy the application to a cloud platform

---

## 13. Author

**Aatequa Ansari**

---

## 14. License

This project is for educational and research purposes. Please ensure proper permissions and compliance if using it in a professional or clinical setting.
