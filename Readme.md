# Fake News Detector

A machine learning–based web application that classifies news articles as **real** or **fake** using an ensemble of text classification models.

## Features

- **Ensemble model** combining Logistic Regression, Naive Bayes, SGD Classifier, and SVM for robust predictions
- **TF-IDF vectorization** with configurable feature extraction
- **Text preprocessing** (URL removal, handle/hashtag stripping, normalization)
- **FastAPI web interface** for real-time predictions with confidence scores

## Project Structure

```
fake-news-detector/
├── app/
│   ├── main.py           # FastAPI application & prediction API
│   └── templates/
│       └── index.html    # Web UI
├── data/
│   ├── Fake.csv          # Fake news dataset (required)
│   └── True.csv          # Real news dataset (required)
├── models/
│   ├── ensemble.pkl      # Trained ensemble model
│   └── vectorizer.pkl    # TF-IDF vectorizer
├── src/
│   └── train.py          # Training pipeline
├── requirements.txt
└── Readme.md
```

## Prerequisites

- Python 3.8+
- News dataset in `data/` (see [Dataset](#dataset))

## Installation

1. **Clone the repository**

   ```bash
   git clone <repository-url>
   cd fake-news-detector
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Add the dataset**

   Place `Fake.csv` and `True.csv` in the `data/` directory. Both files should have columns such as `title` and `text`.

## Usage

### Training the Model

From the project root:

```bash
python src/train.py
```

This script will:

- Load and preprocess the dataset
- Train the ensemble model with an 80/20 train–test split
- Print a classification report
- Save the model and vectorizer to `models/`

### Running the Web App

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser and paste a news article to get a prediction and confidence score.

## Dataset

The model expects a dataset with fake and real news samples. A suitable source is the [Fake and Real News Dataset](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset) on Kaggle.

Required format:

- **Fake.csv** – fake news articles
- **True.csv** – real news articles  
- Each file should include `title` and `text` columns

## API

| Endpoint   | Method | Description                          |
|-----------|--------|--------------------------------------|
| `/`       | GET    | Renders the prediction form          |
| `/predict`| POST   | Accepts `news` (form field) and returns classification (Real/Fake) with confidence |

## Tech Stack

- **Backend:** FastAPI, Uvicorn  
- **ML:** scikit-learn, pandas, NumPy, joblib  
- **Templates:** Jinja2  

## License

This project is for educational and demonstration purposes.
