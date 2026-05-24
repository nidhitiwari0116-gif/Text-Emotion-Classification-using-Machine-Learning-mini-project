import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Load dataset
data = pd.read_csv("dataset.csv")

# Features and labels
X = data["text"]
y = data["emotion"]

# Convert text into numbers
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=2000
)

X_vectorized = vectorizer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Train model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Test predictions
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# User input
while True:
    user_text = input("\nEnter text (or type exit): ")

    if user_text.lower() == "exit":
        break

    transformed = vectorizer.transform([user_text])

    prediction = model.predict(transformed)

    print("Predicted Emotion:", prediction[0])