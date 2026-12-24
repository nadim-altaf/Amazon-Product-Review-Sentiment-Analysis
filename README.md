# Amazon Product Review Sentiment Analysis

A machine learning project that classifies Amazon reviews as positive or negative, using Python, Pandas, NumPy and Scikit-learn.

## Steps
1. Load and clean 20,000 labelled reviews
2. Split into 80% training and 20% test data
3. Convert text to TF-IDF features
4. Compare Logistic Regression, Naive Bayes and Linear SVM with cross-validation
5. Evaluate the best model and predict new reviews

## Results (Linear SVM, test data)
| Metric | Score |
|---|---|
| Accuracy | 92.3% |
| F1-score, positive | 0.949 |
| F1-score, negative | 0.839 |

About 76% of reviews are positive, so calling every review positive would already score 76.1% accuracy.

![Confusion matrix](confusion_matrix.png)

## Run
Open `sentiment_analysis.ipynb` in Google Colab and choose Runtime > Run all.

To run locally: `pip install -r requirements.txt`, then open the notebook in VS Code.

## Limitations
The model only predicts positive or negative. Many reviews are of mobile apps, so results may differ for other products. Sarcasm and mixed opinions can be misread.

## Dataset
[PyCaret datasets](https://github.com/pycaret/pycaret/tree/master/datasets)
