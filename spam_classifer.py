
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

print("EMAIL SPAM CLASSIFICATION SYSTEM")
print("--------------------------------")

# Load dataset
data = pd.read_csv("emails.csv")

data = data.dropna(subset=["text", "label"])

# Prepare input and output
X = data["text"].astype(str)
y = data["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create Machine Learning model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=5000
    )),
    ("classifier", MultinomialNB())
])

# Train model
print("\nTraining the model...")
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nMODEL TRAINING COMPLETED!")
print("Total Emails:", len(data))
print("Training Emails:", len(X_train))
print("Testing Emails:", len(X_test))
print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Test new emails
print("\nEMAIL SPAM PREDICTION")
print("---------------------")

while True:
    email = input("\nEnter an email (or type exit): ")

    if email.lower() == "exit":
        print("Thank you for using Spam Classifier!")
        break

    result = model.predict([email])[0]

    print("Predicted Category:", result.upper())
