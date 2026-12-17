# SMS Spam Detection Using Machine Learning

## Project Overview
This project uses Machine Learning to classify SMS messages as **Spam** or **Ham (Not Spam)**.

It uses the Multinomial Naive Bayes algorithm with two different text feature extraction techniques:
- Bag of Words (BoW)
- TF-IDF (Term Frequency-Inverse Document Frequency)

## Technologies Used
- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Bag of Words
- TF-IDF
- Multinomial Naive Bayes

## Dataset
SMS Spam Collection Dataset from the UCI Machine Learning Repository.

The dataset contains SMS messages labelled as ham or spam.

Dataset source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Project Workflow
1. Load the SMS dataset.
2. Explore the dataset.
3. Split the data into training and testing sets.
4. Extract text features using BoW and TF-IDF.
5. Train Multinomial Naive Bayes models.
6. Evaluate model performance using accuracy, classification reports, and confusion matrices.
7. Predict whether a newly entered SMS is spam or ham.

## How to Run

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the project
```bash
python main.py
```

## Features
- SMS text preprocessing demonstrations.
- Bag of Words and TF-IDF feature extraction.
- Spam classification using Naive Bayes.
- Model evaluation.
- Prediction for new SMS messages.

## Author
Bhargavi Arige