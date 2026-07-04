# 🍎 Fruit Freshness Detection

An end-to-end machine learning and deep learning project for detecting fruit freshness from images.

## 📌 Project Overview

This project classifies fruit images based on their freshness using both traditional machine learning and deep learning approaches.

The project compares four models:

### Machine Learning
- Logistic Regression
- Support Vector Machine (SVM)

### Deep Learning
- Custom Convolutional Neural Network (CNN)
- MobileNet

The project includes image preprocessing, model training, model comparison, real-image testing, and an interactive Streamlit web application.

## 🍎 Supported Fruits

The dataset contains images of fruits such as:

- Apple
- Banana
- Orange

The models classify the fruits according to the classes available in the training dataset.

## 📂 Project Structure

```text
fruit-freshness-detection/
│
├── saved_models/
│
├── notebooks/
│   ├── svm_logistic_regression.ipynb
│   ├── cnn_mobilenet.ipynb
│   ├── test_ml_models.ipynb
│   └── test_deep_learning_models.ipynb
│
├── dataset/
│   ├── train/
│   └── test/
│
├── sample_images/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

## 🤖 Models Used

### Logistic Regression

A traditional machine learning classifier used as a baseline model.

### Support Vector Machine

An SVM classifier trained on extracted image features for fruit freshness classification.

### Custom CNN

A convolutional neural network trained directly on fruit images to learn visual features.

### MobileNet

A lightweight transfer learning model used for efficient image classification.

## ⚙️ Project Workflow

1. Load the fruit image dataset
2. Preprocess and resize images
3. Extract image features
4. Train Logistic Regression and SVM models
5. Train Custom CNN and MobileNet models
6. Evaluate and compare model performance
7. Test models on unseen fruit images
8. Deploy the prediction system using Streamlit

## 🛠️ Technologies Used

- Python
- NumPy
- OpenCV
- Scikit-learn
- TensorFlow
- Keras
- MobileNet
- Streamlit
- Joblib
- Jupyter Notebook

## 🚀 Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Navigate to the project folder:

```bash
cd fruit-freshness-detection
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Run the Streamlit application:

```bash
streamlit run app.py
```

## 📁 Dataset

The complete dataset is excluded from the GitHub repository because of its large size.

The dataset is kept locally inside:

```text
dataset/
├── train/
└── test/
```

## 🔮 Future Improvements

- Add more fruit varieties
- Improve model accuracy
- Display prediction confidence scores
- Add freshness percentage estimation
- Deploy the application online
- Add mobile application support

## 👨‍💻 Author

**Pratik Das**

M.Tech  
IIT Kharagpur

## 📄 License

This project is licensed under the MIT License.

## 🚀 Live Demo

Try the deployed application here:

**[Launch Fruit Freshness Detection App](https://fruit-freshness-detection-pratik.streamlit.app/)**