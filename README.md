# Amazon Product Review Sentiment Analysis

A machine learning project that classifies Amazon reviews as positive or negative, using Python, Pandas, NumPy and Scikit-learn.

## Steps
1. Load and clean 20,000 labelled reviews
2. Split into 80% training and 20% test data
3. Convert text to TF-IDF features
4. Compare Logistic Regression, Naive Bayes and Linear SVM with cross-validation
5. Tune the best model with grid search
6. Evaluate it and predict new reviews

## Results (Linear SVM, test data)
| Metric | Score |
|---|---|
| Accuracy | 92.4% |
| F1-score, positive | 0.950 |
| F1-score, negative | 0.844 |

About 76% of reviews are positive, so calling every review positive would already score 76.1% accuracy.

![Confusion matrix](confusion_matrix.png)

![Most influential words](top_words.png)

## Run
Open `sentiment_analysis.ipynb` in Google Colab and choose Runtime > Run all.

To run locally: `pip install -r requirements.txt`, then open the notebook in VS Code.

## Limitations
The model only predicts positive or negative. Many reviews are of mobile apps, so results may differ for other products. Sarcasm and mixed opinions can be misread.

## Dataset
[PyCaret datasets](https://github.com/pycaret/pycaret/tree/master/datasets)

## Web app
Run the demo on your computer, then type a review in the browser page that opens:

    pip install -r requirements.txt
    streamlit run app.py

The app trains the model when it first starts, so it needs an internet connection and a short wait.

## App screenshots
![Positive review result](screenshots/app_positive.png)
![Negative review result](screenshots/app_negative.png)
