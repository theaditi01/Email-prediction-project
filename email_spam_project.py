# Email Spam Detection using Machine Learning

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load dataset
data = pd.read_csv("spam.csv", encoding='latin-1')

# Keep only required columns
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

print("Dataset Loaded Successfully")
print(data.head())

# 2. Convert labels to binary values
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# 3. Split data
X = data['message']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Text Vectorization
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Train Model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

print("Model training completed")

# 6. Predictions
y_pred = model.predict(X_test_vec)

# 7. Evaluation
print("\nModel Performance:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 8. Test with custom email
sample_email = ["Congratulations! You won a free gift card. Click now"]
sample_vec = vectorizer.transform(sample_email)
prediction = model.predict(sample_vec)

if prediction[0] == 1:
    print("\nSample Email Prediction: SPAM")
else:
    print("\nSample Email Prediction: NOT SPAM")
