# 🧠 Sentiment Analysis – Vaccination Tweets

### Zindi Africa | Supervised Learning Challenge

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-green)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 📌 Project Overview

This project implements a supervised machine learning pipeline to predict sentiment polarity in vaccination-related tweets.

The dataset was provided via a Zindi Africa challenge focused on analyzing public sentiment toward vaccination using social media data.

The objective was to build a predictive model that estimates sentiment scores within the continuous range:

* **-1.0** → Negative
* **0.0** → Neutral
* **1.0** → Positive

The evaluation metric used in the competition was **Root Mean Squared Error (RMSE)**.

---

## 🎯 Business & Analytical Context

Understanding vaccine-related sentiment helps:

* Public health authorities monitor misinformation
* Governments adjust communication strategies
* Researchers analyze public trust trends
* Health campaigns measure public perception

This project demonstrates how Natural Language Processing (NLP) can be applied to real-world public health analytics.

---

## 📊 Dataset Description

The dataset contains:

| Column      | Description                               |
| ----------- | ----------------------------------------- |
| `tweet_id`  | Unique tweet identifier                   |
| `safe_text` | Cleaned tweet text                        |
| `label`     | Sentiment score (-1, 0, 1) *(Train only)* |

Files used:

* `Train.csv`
* `Test.csv`
* `SampleSubmission.csv`

---

## 🏗️ Methodology

The solution follows a structured NLP + Regression modeling workflow.

---

### 1️⃣ Data Preprocessing

* Converted text to lowercase
* Removed punctuation and special characters
* Removed stopwords using NLTK
* Handled missing values
* Created a `clean_text` feature column

Text cleaning reduces noise and improves model learning efficiency.

---

### 2️⃣ Feature Engineering – TF-IDF

Text data was transformed into numerical vectors using:

**TF-IDF (Term Frequency–Inverse Document Frequency)**

Configuration:

* `max_features = 5000`

TF-IDF captures the relative importance of words while reducing the impact of frequent but less informative terms.

Output:

* High-dimensional sparse feature matrix
* Suitable for linear models

---

### 3️⃣ Model Selection – Linear Regression

A **Linear Regression** model was used because:

* The target variable is continuous
* The evaluation metric is RMSE
* Linear models perform well on high-dimensional sparse text features
* Provides a strong baseline

Model training:

```python
model = LinearRegression()
model.fit(X_train, y_train)
```

---

### 4️⃣ Prediction & Post-Processing

* Generated predictions on the test dataset
* Rounded predictions to {-1, 0, 1}
* Mapped to Zindi’s required submission scale:

  * -1 → -0.532
  * 0 → 0
  * 1 → 0.912

This ensured compliance with competition submission requirements.

---

## 📈 Model Performance

* Linear Regression provided stable baseline performance.
* TF-IDF effectively captured sentiment-indicative terms.
* The pipeline successfully generated competition-ready predictions.

Future improvements could include:

* Ridge / Lasso regularization
* Logistic Regression (classification framing)
* Gradient Boosting
* Transformer-based models (e.g., BERT)
* Cross-validation and hyperparameter tuning

---

## 📏 Evaluation Metric

**Root Mean Squared Error (RMSE)**

[
RMSE = \sqrt{\frac{1}{n} \sum (y_{true} - y_{pred})^2}
]

Lower RMSE indicates better predictive accuracy.

---

## 📂 Project Structure

```
📦 Vaccination-Sentiment-Analysis
│
├── Train.csv
├── Test.csv
├── SampleSubmission.csv
├── Sentiment_Analysis_Notebook.ipynb
├── submission.csv
└── README.md
```

---

## 📦 Deliverables

✔ Cleaned and well-documented Jupyter Notebook
✔ `submission.csv` uploaded to Zindi
✔ Leaderboard score screenshot
✔ Technical documentation

---

## 🔍 Key Learnings

* Text preprocessing significantly affects NLP model performance.
* TF-IDF remains a strong baseline for classical ML pipelines.
* Linear models are efficient and interpretable for sparse text data.
* Handling missing labels is critical for stable training.
* Output formatting is as important as model performance in competitions.

---

## 🚀 Future Work

* Add n-grams to TF-IDF
* Perform grid search hyperparameter tuning
* Implement cross-validation
* Compare regression vs classification performance
* Deploy model via API

---

## 🛠️ Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* NLTK
* Jupyter Notebook

---

## 👩🏽‍💻 Author

**Pauline Onyango | NeuralNest**

This project demonstrates applied supervised learning, NLP preprocessing, and competition-level model deployment.