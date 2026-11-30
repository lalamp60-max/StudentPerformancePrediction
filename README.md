# 🎓 Student Performance Prediction System

<p align="center">

  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green" />
  <img src="https://img.shields.io/badge/Framework-Streamlit-red?logo=streamlit" />
  <img src="https://img.shields.io/badge/Status-Live-success" />

</p>

<h2 align="center">
  Machine Learning Based Student Academic Performance Analysis
</h2>

<p align="center">

  <a href="https://studentperformanceprediction-4vfq26wuvgwsnk8stqxtws.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_LIVE_DEMO-Click_Here-brightgreen?style=for-the-badge" />
  </a>

  <a href="https://github.com/lalamp60-max/StudentPerformancePrediction">
    <img src="https://img.shields.io/badge/GitHub-Repository-black?style=for-the-badge&logo=github" />
  </a>

</p>

A Machine Learning Based Web Application that predicts students' final academic marks using their study hours, attendance percentage, previous examination scores, and assignment scores.

The application is developed using Python, Machine Learning, Pandas, NumPy, Scikit-learn, Matplotlib, and Streamlit.

## 📌 Project Overview

The Student Performance Prediction System helps estimate a student's academic performance based on important academic factors.

Users can enter student details and predict final examination marks using a trained Random Forest Regression model.

The application also provides performance analytics, prediction history, downloadable reports, dataset upload functionality, and model evaluation metrics.

## 🎯 Objectives

- Predict students' final examination marks using Machine Learning.
- Analyze important factors affecting academic performance.
- Provide an interactive and user-friendly dashboard.
- Maintain student prediction history.
- Generate downloadable prediction reports.
- Evaluate Machine Learning model performance.

## ✨ Features

### 1. Home Dashboard
- Display total student records.
- Show average final marks.
- Display average attendance.
- View student dataset.

### 2. Student Performance Prediction
- Enter student name.
- Enter daily study hours.
- Enter attendance percentage.
- Enter previous examination score.
- Enter assignment score.
- Predict final examination marks.
- Display performance category.
- Visualize predicted marks.

### 3. Prediction History
- Save student prediction details.
- View previous predictions.
- Download prediction history as CSV.

### 4. Download Prediction Report
- Generate individual student prediction reports.
- Download prediction results in PDF format.

### 5. Dataset Upload
- Upload student datasets in CSV format.
- Analyze uploaded student records.

### 6. Analytics
- Study Hours vs Final Marks.
- Attendance vs Final Marks.
- Previous Score vs Final Marks.
- Assignment Score vs Final Marks.
- Marks distribution.
- Performance statistics.
- Correlation heatmap.

### 7. Model Performance
- Mean Absolute Error (MAE).
- R² Score.
- Training dataset records.
- Model evaluation details.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Processing |
| NumPy | Numerical Operations |
| Scikit-learn | Machine Learning |
| Random Forest Regressor | Marks Prediction |
| Matplotlib | Data Visualization |
| Streamlit | Web Application |
| ReportLab | PDF Report Generation |
| CSV | Dataset Storage |

## 🤖 Machine Learning Algorithm

**Random Forest Regression**

The model uses the following input features:

- Study Hours
- Attendance
- Previous Score
- Assignment Score

**Target Variable:**
- Final Marks

The dataset is divided into:
- 80% Training Data
- 20% Testing Data

## 📂 Project Structure

```text
StudentPerformance/
│
├── .streamlit/
│   └── config.toml
│
├── dataset/
│   └── student_data.csv
│
├── uploaded_datasets/
│
├── app.py
├── model.py
├── student_model.pkl
├── model_metrics.json
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/lalamp60-max/StudentPerformancePrediction.git
```

### Step 2: Open Project Folder

```bash
cd StudentPerformance
```

### Step 3: Create Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Train the Machine Learning Model

```bash
python model.py
```

### Step 7: Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser:

```text
http://localhost:8501
```

## 📊 Model Evaluation

The model is evaluated using:

**Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted marks.

**R² Score:** Measures how well the model explains variations in the target variable.

The initial sample dataset produced the following evaluation results:

- MAE: 1.53
- R² Score: 0.9593

These results are based on a small sample dataset and should not be interpreted as guaranteed real-world prediction accuracy.

## 🔮 Future Enhancements

- Student performance comparison.
- More advanced Machine Learning algorithms.
- Personalized academic recommendations.
- Interactive student performance reports.
- Cloud database integration.
- Live deployment.

---

## 📸 Project Screenshots

### 🏠 Home Dashboard

![Home Dashboard](screenshots/home.png)

### 🎯 Student Performance Prediction

![Prediction Form](screenshots/prediction.png)

### 📊 Prediction Result

![Prediction Result](screenshots/result.png)

### 📜 Prediction History

![Prediction History](screenshots/history.png)

### 📈 Analytics Dashboard

![Analytics](screenshots/analytics.png)

### 🤖 Model Performance

![Model Performance](screenshots/model-performance.png)

---

## 🌐 Live Demo

Try the application here:

https://studentperformanceprediction-4vfq26wuvgwsnk8stqxtws.streamlit.app/

## 💻 GitHub Repository

https://github.com/lalamp60-max/StudentPerformancePrediction

---

## 👩‍💻 Developed By

**Padmini Lalam**

Information Technology Student

## 📜 License

This project is developed for educational and academic purposes.
