import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample dataset
data = {
    "text": [
        "Win money now",
        "Hello friend",
        "Claim your free prize",
        "Let's meet tomorrow",
        "Limited time offer",
        "How are you?"
    ],
    "label": [
        "spam",
        "ham",
        "spam",
        "ham",
        "spam",
        "ham"
    ]
}

# Create dataframe
df = pd.DataFrame(data)

# Inputs and outputs
X = df["text"]
y = df["label"]

# Convert text to numbers
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_vectorized, y)

# Test message
message = ["You won free money"]

# Convert test message
message_vectorized = vectorizer.transform(message)

# Predict
prediction = model.predict(message_vectorized)

print("Prediction:", prediction[0])