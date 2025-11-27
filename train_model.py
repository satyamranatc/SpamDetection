import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string
import os

# Download NLTK data
nltk.download('stopwords')

def preprocess_text(text):
    ps = PorterStemmer()
    text = text.lower()
    text = nltk.word_tokenize(text)
    
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    
    text = y[:]
    y.clear()
    
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(ps.stem(i))
            
    return " ".join(y)

def train():
    print("Loading dataset...")
    try:
        df = pd.read_csv('data/spam.csv', encoding='latin1')
    except FileNotFoundError:
        print("Error: data/spam.csv not found.")
        return

    # Drop unnecessary columns and rename
    df.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], inplace=True, errors='ignore')
    df.rename(columns={'v1': 'target', 'v2': 'text'}, inplace=True)

    # Encode target
    from sklearn.preprocessing import LabelEncoder
    encoder = LabelEncoder()
    df['target'] = encoder.fit_transform(df['target'])

    # Remove duplicates
    df = df.drop_duplicates(keep='first')

    print("Preprocessing text (this might take a while)...")
    # Ensure punkt is downloaded for tokenization
    nltk.download('punkt')
    nltk.download('punkt_tab')
    
    df['transformed_text'] = df['text'].apply(preprocess_text)

    X = df['transformed_text'].values
    y = df['target'].values

    print("Vectorizing...")
    tfidf = TfidfVectorizer(max_features=3000)
    X = tfidf.fit_transform(X).toarray()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

    print("Training model...")
    mnb = MultinomialNB()
    mnb.fit(X_train, y_train)

    y_pred = mnb.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    print("Saving model and vectorizer...")
    if not os.path.exists('model'):
        os.makedirs('model')
        
    pickle.dump(tfidf, open('model/vectorizer.pkl', 'wb'))
    pickle.dump(mnb, open('model/model.pkl', 'wb'))
    print("Done!")

if __name__ == "__main__":
    train()
