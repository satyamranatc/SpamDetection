# 📨 Spam Mail Detector

A machine learning-based web application that detects whether an email or SMS message is **Spam** or **Ham** (Not Spam). Built with Python and Streamlit.

## 🚀 Features

- **Real-time Classification**: Instantly checks if a message is spam.
- **Interactive UI**: Clean and simple interface using Streamlit.
- **Pre-trained Model**: Uses a trained Machine Learning model for accurate predictions.
- **Sample Messages**: Quick-test buttons with common spam and ham examples.

## 🛠️ Technologies Used

- **Python**: Core programming language.
- **Streamlit**: For the web interface.
- **Scikit-learn**: For machine learning model and vectorization.
- **NLTK**: For natural language processing (tokenization, stopwords, stemming).
- **Pandas**: For data handling.

## 📂 Project Structure

```
SpamDetection/
├── app.py              # Main Streamlit application
├── train_model.py      # Script to train the model (if needed)
├── requirements.txt    # Project dependencies
├── model/              # Directory containing trained models
│   ├── model.pkl       # Trained classifier
│   └── vectorizer.pkl  # TF-IDF vectorizer
└── data/               # Directory for dataset (if applicable)
```

## 💿 Installation & Setup

1.  **Clone the repository** (or download the files):
    ```bash
    git clone <repository-url>
    cd SpamDetection
    ```

2.  **Create a virtual environment** (optional but recommended):
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the application**:
    ```bash
    streamlit run app.py
    ```

## 🧠 How It Works

1.  **Preprocessing**: The input text is converted to lowercase, tokenized, and stripped of special characters and stopwords. Stemming is applied to reduce words to their root form.
2.  **Vectorization**: The processed text is transformed into numerical vectors using a pre-trained TF-IDF Vectorizer.
3.  **Prediction**: The vector is passed to the trained model (e.g., Naive Bayes) to predict the class (Spam or Ham).
4.  **Result**: The application displays the result with a visual indicator.

## 📝 Usage

- Open the app in your browser (usually at `http://localhost:8501`).
- Type a message in the text area or click one of the "Sample" buttons.
- Click **Predict**.
- View the result!

---
*Created by Satyam Rana*
