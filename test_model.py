import joblib

# Load saved model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Take message from user
message = input("Enter a message: ")

# Convert message into numbers
message_tfidf = vectorizer.transform([message])

# Predict
prediction = model.predict(message_tfidf)

# Display result
if prediction[0] == "spam":
    print("⚠️ SPAM MESSAGE!")
else:
    print("✅ LEGITIMATE MESSAGE (HAM)")