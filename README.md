# Yelp Review NLP Classification

This project focuses on classifying Yelp reviews into either **1-star** or **5-star** categories based on the text content. The goal is to predict whether a review is positive or negative using natural language processing (NLP) techniques.

## Dataset
The dataset is sourced from Kaggle and contains 10,000 Yelp reviews. Each review includes:  
- `text`: The review content  
- `stars`: Rating given by the user (1–5)  
- `cool`, `useful`, `funny`: Votes received from other users  
- `business_id`, `user_id`, `review_id`, `type`, `date`

## Exploratory Data Analysis (EDA)
- Created a **text length** feature to count the number of words in each review.  
- Visualized text length distributions, boxplots, and countplots grouped by star ratings.  
- Observed correlations between numeric columns (`cool`, `useful`, `funny`, `text length`).  

## NLP Classification Task
- Focused on **binary classification**: only 1-star and 5-star reviews.  
- Features (`X`) = review text, Labels (`y`) = star rating.  
- Applied **CountVectorizer** to convert text to numeric features.  
- Split data into **training (70%)** and **testing (30%)** sets.  

## Model Training
- Trained a **Multinomial Naive Bayes** classifier.  
- Achieved the following results:

### Confusion Matrix
[[159 69]
[ 22 976]]


### Classification Report
| Label | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| 1     | 0.88      | 0.70   | 0.78     | 228     |
| 5     | 0.93      | 0.98   | 0.96     | 998     |
| **Accuracy** |  |  | **0.93** | 1226 |

## Pipeline with TF-IDF
- Implemented a **Pipeline** combining `CountVectorizer`, `TfidfTransformer`, and `MultinomialNB`.  
- Re-trained and evaluated the model using the pipeline.  
- Observed that the pipeline favored the majority class (5-star reviews) due to class imbalance.  

### Pipeline Classification Report
| Label | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| 1     | 0.00      | 0.00   | 0.00     | 228     |
| 5     | 0.81      | 1.00   | 0.90     | 998     |
| **Accuracy** |  |  | **0.81** | 1226 |

## Tools & Libraries
- Python 3  
- pandas, numpy  
- matplotlib, seaborn  
- scikit-learn (CountVectorizer, TfidfTransformer, MultinomialNB, Pipeline)  

## Conclusion
- The Naive Bayes model achieved **93% accuracy** for binary classification.  
- Pipeline with TF-IDF shows the impact of **class imbalance** on predictive performance.  
- Further improvements can include **resampling**, **class weighting**, or using more advanced models like **Logistic Regression** or **Gradient Boosting**.
