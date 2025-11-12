import pandas as pd
from sklearn.model_selection import train_test_split

file_path = 'E:\\Machine_Learning_Lab\\mini_project\\tweets_cleaned.csv' 
data = pd.read_csv(file_path)


train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)

train_data.to_csv('tweets_train.csv', index=False)
test_data.to_csv('tweets_test.csv', index=False)

print("Data split into training and testing sets.")
print("Training set saved as 'tweets_train.csv'.")
print("Testing set saved as 'tweets_test.csv'.")
