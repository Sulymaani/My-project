# Test Case Classification using Machine Learning

## Overview
This project applies Machine Learning to **Automated Test Case Classification**. It analyzes natural language text from software requirements and test cases to predict whether they are **Positive** (valid functionality) or **Negative** (error/failure scenarios).

## Dataset
* **File:** `Labelled_Test_Cases.csv`
* **Size:** 3,000 records
* **Input:** Text descriptions of test cases.
* **Labels:** `Pos` (Positive) vs `Neg` (Negative).

## Methodology
The project uses **Natural Language Processing (NLP)** techniques:
1.  **Data Cleaning:** Handling CSV parsing errors and merging spillover text.
2.  **TF-IDF Vectorization:** Converting text into numerical features.
3.  **Model Comparison:**
    * Naïve Bayes (MultinomialNB)
    * Logistic Regression
    * XGBoost Classifier

## How to Run
1.  Install the required libraries:
    ```bash
    pip install pandas numpy scikit-learn xgboost
    ```
2.  Ensure `Labelled_Test_Cases.csv` is in the project folder.
3.  Run the classification script:
    ```bash
    python test_case_classifier.py
    ```

## Results
The models are evaluated on Accuracy, Precision, Recall, and F1-Score to determine which algorithm best distinguishes between positive and negative test scenarios.