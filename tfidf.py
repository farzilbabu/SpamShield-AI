import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load dataset
data = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Convert messages into numerical values
X = vectorizer.fit_transform(data["message"])

# Display results
print("Original message:")
print(data["message"][0])

print("\nTF-IDF matrix shape:")
print(X.shape)

print("\nFirst 10 words:")
print(vectorizer.get_feature_names_out()[:10])

print("\nNumerical representation:")
print(X[0].toarray())