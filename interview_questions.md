# Logistic Regression - Interview Questions

## 1. What is Logistic Regression?
Logistic Regression is a supervised machine learning algorithm
used for classification problems. It predicts the probability
of an observation belonging to a particular class.

## 2. What is the difference between Linear and Logistic Regression?
Linear Regression predicts continuous numerical values.
Logistic Regression predicts class probabilities.

## 3. What is the Sigmoid Function?
The sigmoid function converts any real number into a value
between 0 and 1.

Formula:
S(z) = 1 / (1 + e^(-z))

## 4. What is Precision and Recall?
Precision measures how many predicted positive cases are
actually positive.

Recall measures how many actual positive cases are
correctly identified.

## 5. What is a Confusion Matrix?
A confusion matrix evaluates a classification model using:
- True Positive (TP)
- True Negative (TN)
- False Positive (FP)
- False Negative (FN)

## 6. What is ROC-AUC?
ROC is a curve that plots the true positive rate against
the false positive rate at different thresholds.

AUC measures the model's ability to distinguish between
classes. A higher AUC generally indicates better performance.

## 7. What is Threshold Tuning?
Threshold tuning is the process of adjusting the probability
cutoff used to classify observations.

The default threshold is generally 0.5.

## 8. Can Logistic Regression perform Multiclass Classification?
Yes. Logistic Regression can handle multiple classes using
multinomial logistic regression or one-vs-rest strategies.

# Project Summary
Dataset: Breast Cancer Wisconsin Dataset
Algorithm: Logistic Regression
Language: Python
Libraries: Scikit-learn, Pandas, NumPy, Matplotlib