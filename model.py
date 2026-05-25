import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
import pickle

DATA_FILE = "email.csv"
VECTOR_FILE = "vectorizer.pkl"
MODEL_FILE = "model.pkl"

def train_model():
    df = pd.read_csv(DATA_FILE)
    x = df["Message"]
    y = df["Category"]

    xtrain, xtest, ytrain, ytest = train_test_split(
        x, y, test_size=0.3, random_state=42
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        max_features=5000,
        min_df=2,
        max_df=0.8,
        lowercase=True
    )
    xtrain_vec = vectorizer.fit_transform(xtrain)
    xtest_vec = vectorizer.transform(xtest)

    model = MultinomialNB(alpha=0.1)
    model.fit(xtrain_vec, ytrain)

    ypred = model.predict(xtest_vec)

    print(classification_report(ytest, ypred))
    print("Accuracy:", accuracy_score(ytest, ypred))
    print(df["Category"].value_counts())

    with open(VECTOR_FILE, "wb") as f:
        pickle.dump(vectorizer, f)

    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)

def predict_text(input_text):
    with open(VECTOR_FILE, "rb") as f:
        vectorizer = pickle.load(f)

    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)

    text_vec = vectorizer.transform([input_text])
    return model.predict(text_vec)[0]

if __name__ == "__main__":
    train_model()
