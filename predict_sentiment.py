import argparse
import re
from pathlib import Path

import joblib

MODEL_PATHS = {
    'logistic': 'logistic_sentiment_model.pkl',
    'naive-bayes': 'nb_sentiment_model.pkl',
}
SENTIMENT_LABELS = {
    0: 'negative',
    1: 'neutral',
    2: 'positive',
}
TEXT_COLUMN_CANDIDATES = ('text', 'tweet', 'content', 'review_text', 'message', 'body')


def clean_text(text):
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'[^\x00-\x7F]+', '', text)
    return text.lower().strip()


def detect_text_column(columns):
    normalized_columns = {column.lower().strip(): column for column in columns}

    for column in TEXT_COLUMN_CANDIDATES:
        if column in normalized_columns:
            return normalized_columns[column]

    for column in columns:
        normalized = column.lower().strip()
        if 'tweet' in normalized or 'text' in normalized:
            return column

    return None


def format_label(value):
    try:
        return SENTIMENT_LABELS.get(int(value), str(value))
    except (TypeError, ValueError):
        return str(value)


def load_artifacts(model_name):
    base_dir = Path(__file__).resolve().parent
    model_path = base_dir / MODEL_PATHS[model_name]
    vectorizer_path = base_dir / 't_fidf_vectorizer.pkl'

    if not model_path.exists():
        raise FileNotFoundError(f'Model file not found: {model_path}')
    if not vectorizer_path.exists():
        raise FileNotFoundError(f'Vectorizer file not found: {vectorizer_path}')

    return joblib.load(model_path), joblib.load(vectorizer_path)


def predict_labels(texts, model, vectorizer):
    cleaned_texts = [clean_text(text) for text in texts]
    features = vectorizer.transform(cleaned_texts)
    predictions = model.predict(features)
    return [format_label(prediction) for prediction in predictions], cleaned_texts


def predict_single(args):
    model, vectorizer = load_artifacts(args.model)
    predictions, cleaned_texts = predict_labels([args.text], model, vectorizer)
    print(f'Text: {args.text}')
    print(f'Cleaned text: {cleaned_texts[0]}')
    print(f'Prediction: {predictions[0]}')


def predict_csv(args):
    import pandas as pd

    model, vectorizer = load_artifacts(args.model)
    input_path = Path(args.input_csv)
    output_path = Path(args.output_csv)

    input_df = pd.read_csv(input_path)
    text_column = args.text_column or detect_text_column(input_df.columns)
    if text_column is None:
        columns = ', '.join(input_df.columns)
        raise ValueError(f'Could not detect a text column. Available columns: {columns}')
    if text_column not in input_df.columns:
        raise ValueError(f'Text column not found: {text_column}')

    text_values = input_df[text_column].fillna('').astype(str)
    predictions, cleaned_texts = predict_labels(text_values.tolist(), model, vectorizer)

    output_df = input_df.copy()
    output_df['cleaned_text'] = cleaned_texts
    output_df['predicted_sentiment'] = predictions
    output_df.to_csv(output_path, index=False)
    print(f'Predicted {len(output_df)} rows from {input_path}')
    print(f'Wrote predictions to {output_path}')


def parse_args():
    parser = argparse.ArgumentParser(description='Predict tweet sentiment with saved models.')
    parser.add_argument(
        '--model',
        choices=sorted(MODEL_PATHS),
        default='logistic',
        help='Saved model to use for prediction.'
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--text', help='Single tweet or text to classify.')
    mode.add_argument('--input-csv', help='CSV file with tweet text rows to classify.')
    parser.add_argument('--text-column', help='CSV column containing tweet text.')
    parser.add_argument(
        '--output-csv',
        default='sentiment_predictions.csv',
        help='Output CSV path for batch predictions.'
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.text is not None:
        predict_single(args)
    else:
        predict_csv(args)


if __name__ == '__main__':
    main()
