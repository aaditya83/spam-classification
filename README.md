# Email Spam Classifier

This repository contains a simple email spam classification app built with Python and Streamlit. It uses a trained `MultinomialNB` model to classify email messages as spam or not spam.

## Files

- `app.py`: Streamlit web app for entering email text and showing the classification result.
- `model.py`: Contains the model loading and prediction code.
- `email.csv`: Dataset file used for model training or examples.
- `model.pkl`: Saved trained model file.
- `vectorizer.pkl`: Saved text vectorizer used for feature extraction.
- `requirements.txt`: Python package dependencies.

## Installation

1. Create and activate a Python virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the Streamlit application:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal to use the email spam classifier.

## Notes

- The app expects an existing trained model in `model.pkl` and a text vectorizer in `vectorizer.pkl`.
- Update `model.py` if you need to retrain or modify the prediction pipeline.
