from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline
import numpy as np
import uvicorn

app = FastAPI()

# This is a model that mimics how detectors work (BERT-based classification)
# It's high-performance and catches standard AI patterns
detector = pipeline("text-classification", model="roberta-base-openai-detector")

class TextData(BaseModel):
    text: str

@app.post("/analyze")
async def analyze(data: TextData):
    if not data.text:
        raise HTTPException(status_code=400, detail="No text provided")
    
    # 1. AI Probability Check
    results = detector(data.text)
    ai_prob = results[0]['score'] if results[0]['label'] == 'Fake' else 1 - results[0]['score']
    
    # 2. Burstiness Check (Sentence Length Variation)
    sentences = [s.strip() for s in data.text.split('.') if len(s.split()) > 2]
    lengths = [len(s.split()) for s in sentences]
    burstiness = np.std(lengths) if len(lengths) > 1 else 0

    # Criteria for passing (Perplexity simulator)
    # Higher burstiness (> 5) and Low AI Probability (< 0.20) means it looks human
    passed = ai_prob < 0.30 and burstiness > 6

    return {
        "passed": bool(passed),
        "ai_score": float(ai_prob),
        "burstiness": float(burstiness),
        "feedback": "Try more varying sentence lengths" if burstiness <= 6 else "Good"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
