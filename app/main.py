from fastapi import FastAPI,Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import joblib
import os

app = FastAPI()

#load Model + Vectorizer
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load(os.path.join(BASE_DIR, "models", "ensemble.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "models", "vectorizer.pkl"))

templates = Jinja2Templates(directory="app/templates")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


def _get_model_probabilities(vec):
    """Extract probability measures from each base model in the ensemble for comparison."""
    model_probs = []
    names = {"lr": "Logistic Regression", "nb": "Naive Bayes", "sgd": "SGD", "svm": "SVM"}
    weights = getattr(model, "weights", None)  # F1/precision/recall weights (if trained with weighted voting)
    for i, (name, estimator) in enumerate(model.named_estimators_.items()):
        proba = estimator.predict_proba(vec)[0]
        prob_fake, prob_real = proba[0], proba[1]
        pred = 1 if prob_real >= 0.5 else 0
        entry = {
            "name": names.get(name, name),
            "prob_fake": round(prob_fake * 100, 2),
            "prob_real": round(prob_real * 100, 2),
            "prediction": "Real News" if pred == 1 else "Fake News",
        }
        if weights is not None and i < len(weights):
            entry["weight"] = round(weights[i], 4)
        model_probs.append(entry)
    return model_probs


@app.post("/predict", response_class=HTMLResponse)
def predict(request: Request, news: str = Form(...)):
    vec = vectorizer.transform([news])
    prediction = model.predict(vec)[0]
    prob = model.predict_proba(vec).max()

    label = "Real News" if prediction == 1 else "Fake News"
    model_probs = _get_model_probabilities(vec)

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": label,
            "confidence": round(prob * 100, 2),
            "news_input": news,
            "model_probs": model_probs,
        }
    )