# SpamShield AI
### AI-Based Spam Message Detection System

SpamShield AI is a machine learning application that classifies text messages as Spam or Ham (Legitimate). It uses Natural Language Processing (NLP) and machine learning algorithms to identify unwanted messages.

## Features

- Automated spam message detection.
- Text processing using TF-IDF.
- Machine learning classification.
- Prediction confidence display.
- Recent message analysis history.
- Interactive web interface built using Streamlit.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLP
- TF-IDF Vectorization
- Naive Bayes
- Logistic Regression
- Streamlit
- Joblib

## Machine Learning Models

Two classification algorithms were implemented and compared:

| Algorithm | Accuracy | Spam Recall | Spam F1 Score |
|---|---:|---:|---:|
| Naive Bayes | 96.05% | 70.47% | 82.68% |
| Logistic Regression | 97.31% | 79.87% | 88.81% |

Logistic Regression was selected as the final model based on its performance on the test dataset.

## Dataset

The project uses the SMS Spam Collection dataset.

- Total messages: 5,572
- Legitimate messages (Ham): 4,825
- Spam messages: 747

## Project Structure

```text
email-spam-detection/
│
├── dataset/
│   ├── SMSSpamCollection
│   └── readme
│
├── explore_data.py
├── preprocess.py
├── tfidf.py
├── train_model.py
├── compare_models.py
├── save_model.py
├── test_model.py
├── app.py
│
├── spam_model.pkl
├── tfidf_vectorizer.pkl
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd email-spam-detection
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## Future Improvements

- Support for actual email spam detection.
- Experiment with additional machine learning algorithms.
- Improve spam detection recall.
- Deploy the application online.
- Evaluate performance using cross-validation.

## Author

Developed as a machine learning portfolio project using Python and Scikit-learn.