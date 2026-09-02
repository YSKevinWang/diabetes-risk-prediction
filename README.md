# Diabetes Risk Prediction

This project predicts diabetes risk using health-related features from an existing dataset.

## Current Progress

Finished

## Diabetes Risk Prediction

A machine learning application that estimates a user's diabetes risk based on health factors such as age, BMI, HbA1c level, blood glucose level, hypertension, and heart disease.

The project was built using a dataset of 100,000 patient records and includes data preprocessing, model comparison, threshold tuning, and an interactive Streamlit interface.

## Features
Preprocesses numerical and categorical health data
Compares multiple machine learning models
Uses a Gradient Boosting model for risk prediction
Applies probability threshold tuning to improve detection of higher-risk cases
Calculates BMI from user-provided height and weight
Provides predictions through an interactive Streamlit web application
Tech Stack
Python
pandas
scikit-learn
Streamlit
NumPy
joblib

## Run the Application

Install the required packages:

pip install -r requirements.txt

Then start the Streamlit app:

streamlit run app.py

## Disclaimer

This application is an educational machine learning project and is not intended to provide medical diagnoses or replace professional medical advice.

## Project Structure

```text
diabetes-risk-prediction/
├── data/
├── notebooks/
├── models/
├── src/
│   └── load_data.py
├── README.md
├── requirements.txt
└── app.py
