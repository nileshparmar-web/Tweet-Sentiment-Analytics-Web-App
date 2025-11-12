import joblib 
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
import pandas as pd

data = pd.read_csv('E:\\Machine_Learning_Lab\\mini_project\\tweets_cleaned.csv')

def bin_target(value):
    if value >= 0.5:
        return 'positive'
    elif value <= -0.5:
        return 'negative'
    else:
        return 'neutral'

data['Sentiments'] = data['Sentiments'].apply(bin_target)

encoder = LabelEncoder()
data['Sentiments'] = encoder.fit_transform(data['Sentiments'])

X = data['cleaned_text']
y = data['Sentiments']

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train, y_train)

nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

y_pred_logistic = logistic_model.predict(X_val)
print("Logistic Regression Classification Report:\n", classification_report(y_val, y_pred_logistic))

y_pred_nb = nb_model.predict(X_val)
print("Naive Bayes Classification Report:\n", classification_report(y_val, y_pred_nb))

joblib.dump(logistic_model, 'E:\\Machine_Learning_Lab\\mini_project\\logistic_sentiment_model.pkl')
joblib.dump(nb_model, 'E:\\Machine_Learning_Lab\\mini_project\\nb_sentiment_model.pkl')
joblib.dump(vectorizer, 'E:\\Machine_Learning_Lab\\mini_project\\t_fidf_vectorizer.pkl')
print("Models and vectorizer saved.")

