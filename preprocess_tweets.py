import pandas as pd
import re

def clean_text(text):
    text = re.sub(r'http\S+', '', text)
    
    text = re.sub(r'@\w+', '', text)
    
    text = re.sub(r'#\w+', '', text)
    
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    text = re.sub(r'[^\x00-\x7F]+', '', text) 
    
    text = text.lower()
    
    return text

data = pd.read_csv('E:\\Machine_Learning_Lab\\mini_project\\tweets.csv')

data['cleaned_text'] = data['text'].fillna('') 

data['cleaned_text'] = data['cleaned_text'].apply(clean_text)

data = data.dropna(subset=['Sentiments'])  

data['text'] = data['text'].str.encode('utf-8').str.decode('utf-8', 'ignore')
data['cleaned_text'] = data['cleaned_text'].str.encode('utf-8').str.decode('utf-8', 'ignore')

data.to_csv('tweets_cleaned.csv', index=False)
print("Preprocessing completed and saved to 'tweets_cleaned.csv'.")

