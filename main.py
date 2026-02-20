import os
import tarfile
import urllib.request
import nltk
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

nltk.download('stopwords')

DATA_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
DATA_PATH = "data/aclImdb"
MODEL_PATH = "sentiment_model.pkl"

def download_and_extract():
    if not os.path.exists(DATA_PATH):
        print("Downloading IMDb dataset... (one-time setup)")
        filename = "data/aclImdb_v1.tar.gz"
        urllib.request.urlretrieve(DATA_URL, filename)
        print("Extracting dataset...")
        with tarfile.open(filename, "r:gz") as tar:
            tar.extractall(path="data")
        print("Dataset ready!")
    else:
        print("Dataset already exists.")

def load_imdb_data(data_dir):
    texts = []
    labels = []
    for label_type in ['pos', 'neg']:
        dir_name = os.path.join(data_dir, label_type)
        for fname in os.listdir(dir_name):
            if fname.endswith('.txt'):
                with open(os.path.join(dir_name, fname), encoding='utf-8') as f:
                    texts.append(f.read())
                labels.append(label_type)
    return texts, labels

# Step 1: Ensure dataset
download_and_extract()

# Step 2: If model exists → load directly
if os.path.exists(MODEL_PATH):
    print("Loading saved model... ⚡")
    model = joblib.load(MODEL_PATH)

else:
    print("Training new model... ⏳")

    train_dir = "data/aclImdb/train"
    test_dir = "data/aclImdb/test"

    print("Loading data...")
    X_train, y_train = load_imdb_data(train_dir)
    X_test, y_test = load_imdb_data(test_dir)

    # Use subset for faster training
    # Super fast training subset
    X_train = X_train[:2000]
    y_train = y_train[:2000]
    X_test = X_test[:1000]
    y_test = y_test[:1000]

    model = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', max_features=5000)),
        ('classifier', MultinomialNB())
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

    # Save model
    joblib.dump(model, MODEL_PATH)
    print("Model saved as sentiment_model.pkl")

# Step 3: Predict loop
while True:
    text = input("\nEnter a sentence (or type 'exit'): ")
    if text.lower() == 'exit':
        break
    prediction = model.predict([text])[0]
    print("Sentiment:", prediction)