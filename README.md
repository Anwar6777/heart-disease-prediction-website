# ❤️ Heart Disease Prediction using Machine Learning

A web-based Machine Learning application that predicts whether a patient is likely to have heart disease based on clinical and medical information. The application is built using **Streamlit** and a **Support Vector Machine (SVM)** classifier with a complete preprocessing pipeline.

---

## 📌 Project Overview

Heart disease is one of the leading causes of death worldwide. Early prediction can help healthcare professionals identify high-risk patients and recommend further medical evaluation.

This project uses patient medical attributes to predict the likelihood of heart disease through a trained Machine Learning model.

---

## 🚀 Features

* Interactive and user-friendly Streamlit interface
* Predicts the likelihood of heart disease
* Probability-based prediction confidence
* Patient summary before prediction
* Color-coded prediction results
* Risk level indicator
* Model performance metrics displayed in the sidebar
* Responsive and modern UI
* Educational disclaimer

---

## 📊 Dataset

* **Dataset:** Heart Disease UCI Dataset
* **Problem Type:** Binary Classification

### Features Used

* Age
* Sex
* Dataset (Hospital Source)
* Chest Pain Type
* Resting Blood Pressure
* Serum Cholesterol
* Fasting Blood Sugar
* Resting ECG
* Maximum Heart Rate Achieved
* Exercise-Induced Angina
* ST Depression (Oldpeak)
* ST Segment Slope
* Number of Major Vessels
* Thalassemia

**Target**

* Heart Disease
* No Heart Disease

---

## ⚙️ Data Preprocessing

### Numerical Features

* Missing value imputation using **Median**
* Feature scaling using **StandardScaler**

### Categorical Features

* Missing value imputation using **Most Frequent**
* Encoding using **OneHotEncoder**

### Pipeline

A Scikit-learn `Pipeline` and `ColumnTransformer` were used to combine preprocessing and model training into a single workflow.

---

## 🤖 Machine Learning Models

The following baseline models were evaluated:

* Logistic Regression
* Support Vector Machine (SVM)
* Decision Tree Classifier
* Random Forest Classifier

Hyperparameter tuning was performed for all models.

---

## 🏆 Final Model

**Support Vector Machine (SVM)**

### Selected Parameters

```python
SVC(
    C=0.1,
    kernel="poly",
    degree=4,
    probability=True,
    random_state=42
)
```

---

## 📈 Model Performance

| Metric    | Score      |
| --------- | ---------- |
| Accuracy  | **86.96%** |
| Precision | **85.37%** |
| Recall    | **94.59%** |
| F1 Score  | **89.74%** |
| ROC-AUC   | **84.97%** |

### Cross Validation (5-Fold)

| Metric             | Value      |
| ------------------ | ---------- |
| Average F1 Score   | **0.8463** |
| Standard Deviation | **0.0328** |

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib
* Streamlit

---

## 📂 Project Structure

```text
Heart-Disease-Prediction/
│
├── app.py
├── model.pkl
├── requirements.txt
├── README.md
├── .gitignore
│
├── assets/
│   └── heart.png
```

---

## ▶️ Installation

Clone the repository

```bash
git clone https://github.com/your-username/Heart-Disease-Prediction.git
```

Move into the project folder

```bash
cd Heart-Disease-Prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python -m streamlit run app.py
```

---

## 💻 Application Workflow

1. Enter patient information.
2. Click **Predict Heart Disease**.
3. View the prediction result.
4. Review prediction confidence and estimated risk.
5. Check the patient summary and prediction details.

---

## 📷 Screenshots

Add screenshots of:

* Home Page
* Input Form
<img width="1915" height="972" alt="image" src="https://github.com/user-attachments/assets/77b5ab9f-ab1f-4ede-93fb-29b432b97f83" />
* Patient Summary
* Prediction Result
<img width="1919" height="951" alt="image" src="https://github.com/user-attachments/assets/2468dd74-a510-44d3-baf2-be5bdb1ed2f5" />
* Prediction Confidence
<img width="1919" height="850" alt="image" src="https://github.com/user-attachments/assets/3015ffbd-d7ef-43c7-a09f-fb3125832c81" />

---

## 🌐 Live Demo

[Live Website](https://anwar6777-heart-disease-prediction-website-app-14h44b.streamlit.app/)

---

## ⚠️ Disclaimer

This application is developed for educational and demonstration purposes only.

The prediction is generated using a Machine Learning model and should not be considered a medical diagnosis. Always consult a qualified healthcare professional for proper medical advice and diagnosis.

---

## 👨‍💻 Author

**Anwar Ansari**

* GitHub: [https://github.com/Anwar6777](https://github.com/Anwar6777)

* LinkedIn: [https://linkedin.com/in/anwar-ansari-945114b338](https://linkedin.com/in/anwar-ansari-945114b338)

* Email: [anwaransari66763@gmail.com](mailto:anwaransari66763@gmail.com)
---

## 📜 License

This project is developed for educational and portfolio purposes. All rights reserved.
