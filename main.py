import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
nltk.download('stopwords')

import pandas as pd

data = pd.read_csv(
    "datasets/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

print(data.head())

print("Dataset loaded successfully!")

print("Total messages:", len(data))

print("\nDataset Information")
data.info

print("\nDataset Shape")
print(data.shape)

x=data["message"]
y=data["label"]

print("Messages:",len(x))
print("Labels:",len(y))

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("\nTraining messages:",len(x_train))
print("Testing messages:",len(x_test))
print("Training labels:",len(y_train))
print("Testing labels:",len(y_test))

bow_vectorizer = CountVectorizer()

x_train_bow = bow_vectorizer.fit_transform(x_train)

x_test_bow = bow_vectorizer.transform(x_test)

print("Training data shape:", x_train_bow.shape)
print("Testing data shape:", x_test_bow.shape)

tfidf_vectorizer = TfidfVectorizer()

x_train_tfidf = tfidf_vectorizer.fit_transform(x_train)

x_test_tfidf = tfidf_vectorizer.transform(x_test)

print("TF-IDF Training shape:", x_train_tfidf.shape)
print("TF-IDF Testing shape:", x_test_tfidf.shape)

print("\nMessage distribution:")
print(data["label"].value_counts())

#Model using BOW

bow_model=MultinomialNB()
bow_model.fit(x_train_bow,y_train)
print("\nBag of words model trained successfully!")

#Model using TF-IDF

tfidf_model=MultinomialNB()
tfidf_model.fit(x_train_tfidf,y_train)
print("\nTF-IDF model trained successfully!")

bow_prediction=bow_model.predict(x_test_bow)
print("\nBag Of Words Prediction:")
print(bow_prediction[:10])

tfidf_prediction=tfidf_model.predict(x_test_tfidf)
print("\nTF-IDF Prediction:")
print(tfidf_prediction[:10])

# Evaluate Bag of Words model

bow_accuracy = accuracy_score(y_test, bow_prediction)
print("Bag of Words Accuracy:", bow_accuracy * 100)


# Evaluate TF-IDF model

tfidf_predictions = tfidf_model.predict(x_test_tfidf)

tfidf_accuracy = accuracy_score(y_test, tfidf_predictions)
print("TF-IDF Accuracy:", tfidf_accuracy * 100)

# Classification Report - Bag of Words

print("\nBag of Words Classification Report:")
print(classification_report(y_test, bow_prediction))


# Classification Report - TF-IDF

print("\nTF-IDF Classification Report:")
print(classification_report(y_test, tfidf_predictions))

# Confusion Matrix - Bag of Words

bow_cm = confusion_matrix(y_test, bow_prediction, labels=["ham", "spam"])

print("\nBag of Words Confusion Matrix:")
print(bow_cm)


# Confusion Matrix - TF-IDF

tfidf_cm = confusion_matrix(y_test, tfidf_predictions, labels=["ham", "spam"])

print("\nTF-IDF Confusion Matrix:")
print(tfidf_cm)


data["message_lowercase"]=data["message"].str.lower()

print("\nOriginal message:")
print(data["message"][0])

print("\nLowercase Message:")
print(data["message_lowercase"][0])

import string

data["message_no_punctuation"] = data["message_lowercase"].apply(
    lambda message: message.translate(str.maketrans("", "", string.punctuation))
)

print("\nMessage without punctuation:")
print(data["message_no_punctuation"][0])

from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))

print("Total English stopwords:", len(stop_words))

data["message_no_stopwords"]=data["message_no_punctuation"].apply(
    lambda message:" ".join(
        word for word in message.split()
        if word not in stop_words
    )
)
print("\nMessage without stopwords:")
print(data["message_no_stopwords"][0])

vectorizer=CountVectorizer()
bow_matrix=vectorizer.fit_transform(data["message_no_stopwords"])

print("\nBag of Words Matrix:")
print(bow_matrix)

print("\nVocabulary:")
print(vectorizer.get_feature_names_out())

print("\nMatrix shape:")
print(bow_matrix.shape)

print("\nFirst SMS as numerical vector:")
print(bow_matrix[0].toarray())

print("\nFirst 20 vocabulary words:")
print(vectorizer.get_feature_names_out()[:20])

tfidf_vectorizer = TfidfVectorizer()

tfidf_matrix = tfidf_vectorizer.fit_transform(
    data["message_no_stopwords"]
)

print("\nTF-IDF Matrix:")
print(tfidf_matrix)

print("\nTF-IDF Matrix Shape:")
print(tfidf_matrix.shape)

print("\nFirst 20 Vocabulary Words:")
print(tfidf_vectorizer.get_feature_names_out()[:20])
print("\nBag of Words - First SMS:")
print(bow_matrix[0])

print("\nTF-IDF - First SMS:")
print(tfidf_matrix[0])


data["tokens"]=data["message_no_stopwords"].apply(
    lambda message: message.split()
)
print("\nTokenised message:")
print(data["tokens"][0])
from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')
nltk.download('omw-1.4')

lemmatizer=WordNetLemmatizer()

data["Lemmatized"]=data["tokens"].apply(
    lambda words:[lemmatizer.lemmatize(word) for word in words]
)
print("\nLemmatized words:")
print(data["Lemmatized"][0])



new_message = input("Enter an SMS message: ")

new_message_bow = bow_vectorizer.transform([new_message])

prediction = bow_model.predict(new_message_bow)

print("Prediction:", prediction[0])
# IMPORTING LIBRARIES

import pandas as pd
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# DOWNLOADING NLTK DATA

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')


# LOADING DATASET

data = pd.read_csv(
    "datasets/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

print(data.head())

print("\nDataset loaded successfully!")
print("Total messages:", len(data))

print("\nDataset Information:")
data.info()

print("\nDataset Shape:")
print(data.shape)


# SEPARATING MESSAGES AND LABELS

x = data["message"]
y = data["label"]

print("\nMessages:", len(x))
print("Labels:", len(y))


# SPLITTING DATASET

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining messages:", len(x_train))
print("Testing messages:", len(x_test))
print("Training labels:", len(y_train))
print("Testing labels:", len(y_test))


# BAG OF WORDS FEATURE EXTRACTION

bow_vectorizer = CountVectorizer()

x_train_bow = bow_vectorizer.fit_transform(x_train)
x_test_bow = bow_vectorizer.transform(x_test)

print("\nBag of Words Training shape:", x_train_bow.shape)
print("Bag of Words Testing shape:", x_test_bow.shape)


# TF-IDF FEATURE EXTRACTION

tfidf_vectorizer = TfidfVectorizer()

x_train_tfidf = tfidf_vectorizer.fit_transform(x_train)
x_test_tfidf = tfidf_vectorizer.transform(x_test)

print("\nTF-IDF Training shape:", x_train_tfidf.shape)
print("TF-IDF Testing shape:", x_test_tfidf.shape)


# MESSAGE DISTRIBUTION

print("\nMessage distribution:")
print(data["label"].value_counts())


# TRAINING BAG OF WORDS MODEL

bow_model = MultinomialNB()
bow_model.fit(x_train_bow, y_train)

print("\nBag of Words model trained successfully!")


# TRAINING TF-IDF MODEL

tfidf_model = MultinomialNB()
tfidf_model.fit(x_train_tfidf, y_train)

print("\nTF-IDF model trained successfully!")


# MAKING PREDICTIONS

bow_prediction = bow_model.predict(x_test_bow)
tfidf_prediction = tfidf_model.predict(x_test_tfidf)

print("\nBag of Words Predictions:")
print(bow_prediction[:10])

print("\nTF-IDF Predictions:")
print(tfidf_prediction[:10])


# EVALUATING BAG OF WORDS MODEL

bow_accuracy = accuracy_score(y_test, bow_prediction)

print("\nBag of Words Accuracy:", bow_accuracy * 100)

print("\nBag of Words Classification Report:")
print(classification_report(y_test, bow_prediction))

bow_cm = confusion_matrix(
    y_test,
    bow_prediction,
    labels=["ham", "spam"]
)

print("\nBag of Words Confusion Matrix:")
print(bow_cm)


# EVALUATING TF-IDF MODEL

tfidf_accuracy = accuracy_score(y_test, tfidf_prediction)

print("\nTF-IDF Accuracy:", tfidf_accuracy * 100)

print("\nTF-IDF Classification Report:")
print(classification_report(y_test, tfidf_prediction))

tfidf_cm = confusion_matrix(
    y_test,
    tfidf_prediction,
    labels=["ham", "spam"]
)

print("\nTF-IDF Confusion Matrix:")
print(tfidf_cm)


# TEXT PREPROCESSING EXPERIMENTS

data["message_lowercase"] = data["message"].str.lower()

print("\nOriginal message:")
print(data["message"][0])

print("\nLowercase message:")
print(data["message_lowercase"][0])


# REMOVING PUNCTUATION

data["message_no_punctuation"] = data["message_lowercase"].apply(
    lambda message: message.translate(
        str.maketrans("", "", string.punctuation)
    )
)

print("\nMessage without punctuation:")
print(data["message_no_punctuation"][0])


# REMOVING STOPWORDS

stop_words = set(stopwords.words('english'))

print("\nTotal English stopwords:", len(stop_words))

data["message_no_stopwords"] = data["message_no_punctuation"].apply(
    lambda message: " ".join(
        word for word in message.split()
        if word not in stop_words
    )
)

print("\nMessage without stopwords:")
print(data["message_no_stopwords"][0])


# TOKENIZATION

data["tokens"] = data["message_no_stopwords"].apply(
    lambda message: message.split()
)

print("\nTokenized message:")
print(data["tokens"][0])


# LEMMATIZATION

lemmatizer = WordNetLemmatizer()

data["lemmatized"] = data["tokens"].apply(
    lambda words: [
        lemmatizer.lemmatize(word)
        for word in words
    ]
)

print("\nLemmatized words:")
print(data["lemmatized"][0])


# BAG OF WORDS EXPERIMENT

demo_bow_vectorizer = CountVectorizer()

bow_matrix = demo_bow_vectorizer.fit_transform(
    data["message_no_stopwords"]
)

print("\nBag of Words Matrix:")
print(bow_matrix)

print("\nVocabulary:")
print(demo_bow_vectorizer.get_feature_names_out())

print("\nMatrix shape:")
print(bow_matrix.shape)

print("\nFirst SMS as numerical vector:")
print(bow_matrix[0].toarray())

print("\nFirst 20 vocabulary words:")
print(demo_bow_vectorizer.get_feature_names_out()[:20])


# TF-IDF EXPERIMENT

demo_tfidf_vectorizer = TfidfVectorizer()

tfidf_matrix = demo_tfidf_vectorizer.fit_transform(
    data["message_no_stopwords"]
)

print("\nTF-IDF Matrix:")
print(tfidf_matrix)

print("\nTF-IDF Matrix Shape:")
print(tfidf_matrix.shape)

print("\nFirst 20 Vocabulary Words:")
print(demo_tfidf_vectorizer.get_feature_names_out()[:20])

print("\nBag of Words - First SMS:")
print(bow_matrix[0])

print("\nTF-IDF - First SMS:")
print(tfidf_matrix[0])


# TESTING A NEW SMS MESSAGE

new_message = input("\nEnter an SMS message: ")

new_message_bow = bow_vectorizer.transform([new_message])

prediction = bow_model.predict(new_message_bow)

print("\nPrediction:", prediction[0])
