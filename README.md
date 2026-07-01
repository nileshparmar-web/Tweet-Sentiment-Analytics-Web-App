# Tweet Sentiment Analytics Web App

This project includes saved Logistic Regression and Naive Bayes sentiment models with a TF-IDF vectorizer.

## Files

- `logistic_sentiment_model.pkl`: Logistic Regression sentiment model
- `nb_sentiment_model.pkl`: Naive Bayes sentiment model
- `t_fidf_vectorizer.pkl`: Saved TF-IDF vectorizer
- `predict_sentiment.py`: CLI for single-text and batch CSV prediction
- `train_model.py`: Training script
- `preprocess_tweets.py`: Text preprocessing script
- `split_data.py`: Train and test split helper

## Predict One Text

```bash
python predict_sentiment.py --text "I love this launch"
```

Use the Naive Bayes model:

```bash
python predict_sentiment.py --model naive-bayes --text "This update is not working"
```

## Predict a CSV

The batch command detects common text columns such as `text`, `tweet`, `content`, and `review_text`.

```bash
python predict_sentiment.py --input-csv tweets.csv --output-csv predictions.csv
```

Set a column explicitly when needed:

```bash
python predict_sentiment.py --input-csv tweets.csv --text-column tweet --output-csv predictions.csv
```

The output CSV keeps the original columns and adds `cleaned_text` and `predicted_sentiment`.
