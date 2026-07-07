import os
import re
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import pipeline
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Ensure VADER lexicon is downloaded
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

app = FastAPI(title="Humanify ML Ensemble Engine")

# Configure CORS to allow requests from frontend (e.g., localhost:3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sia = SentimentIntensityAnalyzer()

# Define paths for our experts
model_paths = {
    "agnews": "./models/humanify-roberta-agnews",
    "bbc": "./models/humanify-roberta-bbc",
    "wiki10": "./models/humanify-roberta-wiki10"
}

print("Initializing Neural Mixture of Experts...")
ensembles = {}
try:
    for name, path in model_paths.items():
        if os.path.exists(path):
            print(f"Loading {name} expert from {path}...")
            ensembles[name] = pipeline('fill-mask', model=path, tokenizer='roberta-base', top_k=10)
            
    if not ensembles:
        print("No custom local models found. Falling back to internet 'roberta-base' weights...")
        ensembles["base"] = pipeline('fill-mask', model='roberta-base', top_k=10)
        
    print(f"Ensemble loaded successfully with {len(ensembles)} expert(s)!")
except Exception as e:
    print(f"Failed to load models: {e}")

class SynonymRequest(BaseModel):
    sentence: str
    target_word: str
    tone: str = "neutral"

@app.post("/api/predict")
async def predict_synonym(req: SynonymRequest):
    if not ensembles:
        raise HTTPException(status_code=500, detail="Models failed to load on startup.")

    pattern = re.compile(r'\b' + re.escape(req.target_word) + r'\b', re.IGNORECASE)
    if not pattern.search(req.sentence):
        raise HTTPException(status_code=400, detail="Target word not found as a distinct token.")
    
    masked_sentence = pattern.sub("<mask>", req.sentence, count=1)
    
    # 1. Soft Voting Scoreboard
    scoreboard = {}
    
    # 2. Dynamic Context-Aware Weighting
    # If the user chooses a specific tone/context, we boost the expert best suited for it.
    expert_weights = {name: 1.0 for name in ensembles.keys()}
    
    normalized_tone = req.tone.lower()
    if normalized_tone == "academic" and "wiki10" in expert_weights:
        expert_weights["wiki10"] = 1.5
    elif normalized_tone == "formal" and "agnews" in expert_weights:
        expert_weights["agnews"] = 1.5
    elif normalized_tone == "informal" and "bbc" in expert_weights:
        # BBC might be slightly more narrative/conversational than raw news or wiki
        expert_weights["bbc"] = 1.3
        
    # 3. Collect Predictions from all Experts
    for expert_name, mlm_pipeline in ensembles.items():
        try:
            predictions = mlm_pipeline(masked_sentence)
            if isinstance(predictions, dict):
                predictions = [predictions]
                
            weight = expert_weights.get(expert_name, 1.0)
            
            for pred in predictions:
                word = pred['token_str'].strip().lower()
                score = pred['score']
                
                # Filter out original word, subwords, and punctuation
                if (word != req.target_word.lower() and not word.startswith("##") and word.isalpha()):
                    if word not in scoreboard:
                        scoreboard[word] = 0.0
                    # Apply expert weight to the raw softmax score
                    scoreboard[word] += (score * weight)
                    
        except Exception as e:
            print(f"Expert {expert_name} failed: {e}")
            continue

    # 4. VADER Sentiment Boosting
    # Adjust scores based on desired emotional polarity
    for word in scoreboard.keys():
        sentiment = sia.polarity_scores(word)
        compound = sentiment['compound'] # Ranges from -1.0 to 1.0
        
        if normalized_tone == "positive" and compound > 0.1:
            scoreboard[word] *= (1.0 + compound) # Boost positive words up to 2x
        elif normalized_tone in ["persuasive", "emphatic"]:
            # Boost highly polarizing words (either strong positive or strong negative)
            scoreboard[word] *= (1.0 + abs(compound))
    
    # 5. Finalize the Ensemble Vote
    if not scoreboard:
        return {"original_sentence": req.sentence, "target": req.target_word, "predictions": []}
        
    # Sort by the final averaged and weighted scores
    sorted_synonyms = sorted(scoreboard.items(), key=lambda item: item[1], reverse=True)
    top_3_words = [word for word, score in sorted_synonyms[:3]]
    
    return {
        "original_sentence": req.sentence,
        "masked_sentence": masked_sentence,
        "target": req.target_word,
        "tone_requested": req.tone,
        "predictions": top_3_words
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
