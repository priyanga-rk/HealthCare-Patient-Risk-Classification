# Healthcare Patient Risk Classification

## Project Overview

This end-to-end Data Science project focuses on predicting patient health risk using Machine Learning and Deep Learning techniques based on demographic information, clinical measurements, lifestyle habits, laboratory results and medical history.

The primary objective is to classify patient records into two categories — Low Risk and High Risk. A Flask-based web application integrates the selected machine learning model to demonstrate interactive patient risk prediction.

## Project Objectives

- Analyze demographic, clinical and lifestyle factors associated with health risk.
- Perform data cleaning, exploratory data analysis and feature engineering.
- Develop and compare multiple machine learning classification models.
- Implement an Artificial Neural Network (ANN) for binary classification.
- Identify the best-performing model by prioritizing High Risk recall.
- Develop an interactive web application for patient risk prediction.

## Dataset Description

- **Original records:** 100,100
- **Duplicate records removed:** 100
- **Final records:** 100,000
- **Original columns:** 38
- **Model input features:** 40
- **Numerical features:** 26
- **Categorical features:** 14
- **Target variable:** Health_Risk
- **Dataset type:** Synthetic healthcare dataset
- **Machine learning type:** Supervised Learning – Binary Classification

### Target Class Distribution

| Risk Category | Records | Percentage |
|---|---:|---:|
| Low Risk (0) | 60,006 | 60.01% |
| High Risk (1) | 39,994 | 39.99% |

### Key Feature Categories

**Demographic Information**
- Age, Gender, Height, Weight and BMI

**Clinical Measurements**
- Blood Pressure, Heart Rate, Respiratory Rate and Body Temperature

**Laboratory Indicators**
- Blood Glucose, HbA1c, Total Cholesterol, HDL, LDL and Triglycerides

**Lifestyle Factors**
- Smoking, Alcohol Consumption, Physical Activity, Diet Quality, Sleep and Stress

**Medical History and Healthcare Utilization**
- Family Medical History, Previous Diagnoses, Hospitalizations, Medication Adherence and Healthcare Visits

## Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Keras
- Joblib
- Flask
- HTML, CSS and Jinja
- Jupyter Notebook

## Project Workflow

1. Data Collection and Understanding
2. Data Cleaning and Missing Value Analysis
3. Exploratory Data Analysis (EDA)
4. Correlation Analysis
5. Feature Engineering
6. Stratified Train-Test Split
7. Data Preprocessing using Pipelines
8. Machine Learning Model Training
9. Model Evaluation and Comparison
10. Feature Importance Analysis
11. Hyperparameter Tuning
12. Deep Learning Model Development
13. Best Model Selection and Export
14. Web Application Development

## Feature Engineering

Four additional categorical features were created from existing numerical variables to represent meaningful ranges within the dataset.

| Engineered Feature | Source Feature |
|---|---|
| Age_Group | Age |
| BMI_Category | BMI |
| BP_Category | Systolic Blood Pressure |
| Glucose_Category | Blood Glucose |

## Data Preprocessing

- Median imputation for numerical features.
- Most-frequent imputation for categorical features.
- StandardScaler for numerical feature scaling.
- OneHotEncoder for categorical feature encoding.
- ColumnTransformer and Pipeline for consistent preprocessing.
- Stratified train-test split with 80,000 training records and 20,000 testing records.

## Machine Learning Models

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)
- Gradient Boosting Classifier
- Hyperparameter-Tuned Random Forest

## Deep Learning Model

An Artificial Neural Network (ANN) was developed using the preprocessed dataset containing 66 input features after categorical encoding.

### ANN Architecture

| Layer | Neurons | Activation |
|---|---:|---|
| Hidden Layer 1 | 250 | ReLU |
| Dropout | 30% | — |
| Hidden Layer 2 | 90 | ReLU |
| Dropout | 20% | — |
| Hidden Layer 3 | 55 | ReLU |
| Hidden Layer 4 | 15 | ReLU |
| Output Layer | 1 | Sigmoid |

- **Optimizer:** Adam
- **Loss Function:** Binary Cross-Entropy
- **Epochs:** 10
- **Batch Size:** 32
- **Validation Split:** 20%

## Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 91.72% | 90.59% | **88.49%** | 89.53% | 0.9629 |
| Decision Tree | 77.38% | 71.62% | 71.93% | 71.78% | 0.7647 |
| Random Forest | 86.52% | 86.11% | 79.03% | 82.42% | 0.9359 |
| KNN | 83.95% | 85.54% | 72.03% | 78.21% | 0.8979 |
| Gradient Boosting | 88.74% | 88.38% | 82.71% | 85.45% | 0.9507 |
| Tuned Random Forest | 86.70% | 86.18% | 79.50% | 82.70% | 0.9360 |
| ANN | **92.96%** | **97.18%** | 84.86% | **90.60%** | — |

Precision, recall and F1-score represent performance for the High Risk class. ANN ROC-AUC is excluded because its calculation requires correction for direct comparison.

## Key Findings

- ANN achieved the highest accuracy of 92.96% and F1-score of 90.60%.
- Logistic Regression achieved the highest High Risk recall of 88.49%.
- GridSearchCV was used to optimize Random Forest hyperparameters using recall as the scoring metric.
- Logistic Regression performed better than the tuned Random Forest across the reported evaluation metrics.
- Recall was prioritized during final model selection to reduce the number of High Risk records incorrectly classified as Low Risk.

## Final Model Selection

Logistic Regression was selected as the final model for web application integration based on its performance:

- **Accuracy:** 91.72%
- **Precision:** 90.59%
- **Recall:** 88.49%
- **F1-Score:** 89.53%
- **ROC-AUC:** 0.9629

Although ANN achieved higher overall accuracy, Logistic Regression identified a greater proportion of High Risk records on the test dataset.

## Web Application Development

A Flask-based web application was developed by integrating the trained Logistic Regression pipeline.

### Application Features

- Interactive patient information form.
- Dynamic input fields based on the trained model's features.
- Engineered fields for Age, BMI, Blood Pressure and Glucose categories.
- Input validation and model-compatible categorical options.
- Low Risk or High Risk classification.
- Display of predicted Low Risk and High Risk probabilities.
- Responsive user interface and prediction error handling.

## How to Run the Application

1. Download or clone the project repository.
2. Install the required dependencies using `pip install -r requirements.txt`.
3. Start the Flask application using `python app.py`.
4. Open `http://127.0.0.1:5000` in your browser.
5. Enter demonstration patient details and click Predict Risk.

## Conclusion

This project demonstrates an end-to-end application of Data Science by combining data preprocessing, exploratory data analysis, feature engineering, Machine Learning, Deep Learning and web application development.

Logistic Regression was selected as the final model because of its superior High Risk recall, while ANN demonstrated the potential of Deep Learning to improve overall classification accuracy.

The results are based on the supplied synthetic dataset and require independent clinical validation before any practical healthcare application.

## Future Enhancements

- Probability threshold optimization and calibration.
- Further improvement of High Risk recall.
- Validation using independent healthcare datasets.
- Integration of explainable AI techniques.
- Enhancement of web application functionality and security.
- Cloud deployment of the educational application.

**Disclaimer:** This project is intended for educational and research demonstration purposes only and should not be used for actual clinical diagnosis or patient-care decisions.
