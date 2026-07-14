# Customer Churn Prediction System

## Project Overview
This project is a Machine Learning based Customer Churn Prediction System that predicts whether a customer is likely to leave a company or continue using the service.

The project uses customer behavior, subscription details, service usage, and satisfaction data to build a classification model.

## Problem Statement
Customer churn is a major challenge for companies. Predicting customers who are likely to leave helps businesses take preventive actions and improve customer retention.

## Objective
- Generate and analyze customer data
- Perform data preprocessing
- Understand factors affecting churn
- Build a machine learning classification model
- Predict customer churn

## Dataset Information
A synthetic dataset containing 3000 customer records was created using Python.

### Features Used
- CustomerID
- Age
- Gender
- SubscriptionType
- MonthlyCharges
- TenureMonths
- SupportTickets
- PaymentMethod
- SatisfactionScore
- UsageHoursPerWeek
- Churn (Target Variable)

## Data Preprocessing
Performed preprocessing steps:
- Checked missing values
- Removed duplicate records
- Encoded categorical variables
- Prepared data for machine learning

## Exploratory Data Analysis
The following analysis was performed:
- Churn distribution analysis
- Subscription-wise churn analysis
- Correlation analysis
- Monthly charges distribution

## Visualizations
Created visualizations:
- Churn Distribution Pie Chart
- Churn by Subscription Type Bar Chart
- Correlation Heatmap
- Monthly Charges Histogram

## Machine Learning Model

Algorithm Used:

- Random Forest Classifier

Dataset split:
- Training Data: 80%
- Testing Data: 20%

## Model Evaluation
The model was evaluated using:

- Accuracy Score
- Precision Score
- Recall Score
- F1 Score
- Confusion Matrix
- Classification Report

## Libraries Used

- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## How to Run the Project

1. Install required libraries:
pip install -r requirements.txt

2. Open the notebook:
Customer_Churn_Prediction.ipynb

3. Run all cells.

## Key Insights

- Customers with low satisfaction scores have higher churn probability.
- Short tenure customers are more likely to leave.
- Higher support tickets indicate increased churn risk.
- Customer usage patterns influence retention.

## Future Improvements

- Deploy the model using Streamlit
- Add more machine learning algorithms
- Create an interactive dashboard
- Use real-world customer datasets
