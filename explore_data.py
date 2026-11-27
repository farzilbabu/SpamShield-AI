import pandas as pd

# Load the dataset
data = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Display first 5 messages
print(data.head())

# Display dataset information
print("\nDataset Information:")
print(data.info())

# Count spam and ham messages
print("\nMessage Categories:")
print(data["label"].value_counts())
# Calculate spam percentage
spam_percentage = (data["label"].value_counts()["spam"] / len(data)) * 100

print("\nSpam Percentage:", round(spam_percentage, 2), "%")