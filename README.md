# Personality Prediction Project

This is a machine learning project I built to predict personality traits using a **Random Forest Classifier**. I handled the entire process from data preprocessing to model evaluation.

## Core ML Workflow

My main goal was to implement an end-to-end machine learning pipeline. Here are the key steps involved:

*   **Data Preprocessing:** I started with data cleaning and used **imputation** to handle missing values for both numerical and categorical features.
*   **Feature Engineering:** To prepare the data for the model, I performed **Label Encoding** for binary features and **One-Hot Encoding** for multi-class categorical data. I also applied **Standard Scaling** to normalize the numerical features.
*   **Model Training & Tuning:** I trained a `RandomForestClassifier` on the prepared dataset. To optimize its performance, I implemented **hyperparameter tuning** using `RandomizedSearchCV`, which systematically tested different model configurations to find the best ones.
*   **Evaluation:** Finally, I assessed the model's predictive power using an **accuracy score** and a **confusion matrix** to get a clear picture of its performance.

## How to Run It

To run this on your local machine:

1.  Make sure you have the necessary libraries installed:
    ```
    pip install pandas numpy scikit-learn
    ```
2.  Clone or download the repository.
3.  Execute the script from your terminal:
    ```
    python social_detector.py
    ```
The script will output the final accuracy and confusion matrix.

