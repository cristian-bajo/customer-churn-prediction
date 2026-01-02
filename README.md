# Predicting Customer Churn to Support Retention Decisions

![Python](https://img.shields.io/badge/Python-3.13.5-blue)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit_Learn-orange)
![Status](https://img.shields.io/badge/Status-Completed-green)

###  Project Overview
Customer churn is a major cost for telecommunications companies. This project builds a machine learning pipeline to predict which customers are at risk of leaving. Using a random forest classifier, the model identifies churners with an ROC-AUC of 0.8419.

###  Technical Approach
* Data Cleaning: Handled missing values, removed unnecessary columns, and encoded categorical variables.
* Pipeline: Built a reproducible `Scikit-Learn` pipeline combining `OneHotEncoder`, `StandardScaler`, and the classifier.
* Model Selection: Compared logistic regression (baseline) vs. random forest.
* Handling Imbalance: Used `class_weight='balanced'` to improve recall on the minority churn class.

###  Key Results & Insights
####  Model Performance:
    * ROC-AUC: 0.8419
    * Recall (Churners): ~79% (at standard 0.5 probability threshold)
    * The random forest slightly outperformed logistic regression, better capturing non-linear relationships.

####  Critical Limitation (Loyalty Bias):
    * Error analysis showed that while the model works well overall, it struggles to detect churn among long-term contract holders.
    * The model likely over-weights "Contract Status" as a safety signal, causing it to miss loyal customers who are dissatisfied.

###  Usage
1.  Clone the repo:
    ```bash
    git clone [https://github.com/cristian-bajo/customer-churn-prediction.git)
    ```
2.  Install requirements:
    ```bash
    pip install pandas numpy scikit-learn matplotlib
    ```
3.  Run the notebook:
    ```bash
    jupyter notebook churn_model.ipynb
    ```
