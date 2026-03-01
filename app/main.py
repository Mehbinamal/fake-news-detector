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


@app.post("/predict", response_class=HTMLResponse)
def predict(request: Request, news: str = Form(...)):
    vec = vectorizer.transform([news])
    prediction = model.predict(vec)[0]
    prob = model.predict_proba(vec).max()

    label = "Real News" if prediction == 1 else "Fake News"

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": label,
            "confidence": round(prob * 100, 2),
            "news_input": news
        }
    )