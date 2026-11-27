import pandas as pd
import re

# Load dataset
data = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Function to clean messages
def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation and special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Split sentence into words
    words = text.split()

    return words


# Apply preprocessing
data["cleaned_message"] = data["message"].apply(clean_text)

# Display original and cleaned messages
print(data[["message", "cleaned_message"]].head())