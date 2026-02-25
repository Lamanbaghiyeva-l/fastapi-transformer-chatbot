import torch
import joblib
import random
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pydantic import BaseModel

# ======================
# CONFIG
# ======================
MODEL_DIR = "./ielts_bot_model_retrained"  # Use your trained model
THRESHOLD = 0.5  # Confidence threshold for predictions
MAX_LEN = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Loading model from {MODEL_DIR}...")
print(f"Using device: {device}")

# Load model, tokenizer, and label encoder
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    label_encoder = joblib.load(f"{MODEL_DIR}/label_encoder.pkl")
    model.to(device)
    print(f"✅ Model loaded successfully!")
    print(f"📊 Intents: {label_encoder.classes_.tolist()}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit(1)

# ======================
# Response templates
# ======================
RESPONSES = {
    "grammar_check": [
        "I'll help you check your grammar! Please send me the sentence you'd like me to review.",
        "Sure! Share your sentence and I'll check it for grammar mistakes.",
        "I can help with grammar. What sentence would you like me to check?",
        "Please paste your sentence and I'll correct any grammar errors."
    ],
    
    "writing_task": [
        "Here's an IELTS Writing Task 2 topic: 'Some people believe that unpaid community service should be a compulsory part of high school programs. To what extent do you agree or disagree?'",
        "Writing Task: 'In many countries, people are living in a throwaway society where they use things once and then discard them. What are the causes of this problem and what solutions can you suggest?'",
        "Here's a practice essay topic: 'Some people think that governments should spend more money on railways rather than roads. Others believe the opposite. Discuss both views and give your opinion.'",
        "Writing Task: 'The rise of social media has affected personal relationships and society as a whole. Do the benefits outweigh the drawbacks?'"
    ],
    
    "speaking_practice": [
        "I'll help you practice speaking! Tell me about your hobbies and why you enjoy them.",
        "Great! Let's practice. Describe your hometown and what you like about it.",
        "Practice time! Tell me about a memorable vacation you've had.",
        "Let's practice speaking. Describe your daily routine in detail."
    ],
    
    "speaking_topic": [
        "Here's a speaking topic: Describe a book that you enjoyed reading. You should say: what the book was, when you read it, what it was about, and why you enjoyed it.",
        "Speaking topic: Talk about a skill you would like to learn. Explain why you want to learn it and how you would learn it.",
        "Here's a cue card: Describe a memorable event in your life. Say when it happened, who was with you, and why it was memorable.",
        "Speaking practice: Describe a piece of technology you find useful. Explain how you use it and why it's important to you."
    ],
    
    "general_greeting": [
        "Hello! I'm your IELTS assistant. How can I help you today? You can ask me about grammar, writing tasks, or speaking practice.",
        "Hi there! Ready to practice for your IELTS exam? What would you like to work on?",
        "Hey! I'm here to help with your IELTS preparation. What do you need assistance with?",
        "Good to see you! I can help with grammar checks, writing tasks, and speaking practice. What would you like to do?"
    ],
    
    "thanks": [
        "You're welcome! Let me know if you need more help.",
        "Happy to help! Feel free to ask if you have more questions.",
        "My pleasure! Good luck with your IELTS preparation!",
        "Anytime! Keep practicing and you'll do great!"
    ],
    
    "goodbye": [
        "Goodbye! Best of luck with your IELTS exam! 👋",
        "See you later! Keep up the great work!",
        "Take care! Come back anytime for more practice.",
        "Bye! Remember to practice regularly for best results!"
    ],
    
    "unknown": [
        "I'm not sure I understand. I'm here to help with IELTS preparation - grammar checks, writing tasks, and speaking practice. Could you rephrase your question?",
        "Hmm, I don't quite understand. I specialize in IELTS help. Would you like help with grammar, writing, or speaking?",
        "I'm not sure what you're asking. I can help with IELTS-related questions about grammar, writing tasks, or speaking practice.",
        "I don't understand that question. I'm an IELTS assistant - I can help you with grammar, writing tasks, and speaking practice for your IELTS exam."
    ]
}

# ======================
# FastAPI Setup
# ======================
app = FastAPI(title="IELTS Assistant Chatbot", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create static directory if it doesn't exist
os.makedirs("static", exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# ======================
# Routes
# ======================
@app.get("/")
async def serve_chat():
    """Serve the chat interface at root"""
    return FileResponse('static/index.html')

@app.get("/api")
async def api_root():
    """API root endpoint"""
    return {
        "message": "IELTS Assistant Chatbot API",
        "status": "running",
        "intents": label_encoder.classes_.tolist(),
        "threshold": THRESHOLD,
        "endpoints": {
            "chat": "/ (GET)",
            "api_info": "/api (GET)",
            "health": "/health (GET)",
            "intents": "/intents (GET)",
            "predict": "/predict (POST)"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "model_loaded": True}

@app.get("/intents")
async def get_intents():
    """Get list of all available intents"""
    return {
        "intents": label_encoder.classes_.tolist(),
        "count": len(label_encoder.classes_)
    }

class TextRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    intent: str
    confidence: float
    response: str
    is_confident: bool

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: TextRequest):
    """
    Predict intent and return appropriate response
    """
    if not request.text.strip():
        return PredictionResponse(
            intent="unknown",
            confidence=0.0,
            response="Please say something!",
            is_confident=False
        )
    
    # Tokenize
    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LEN
    ).to(device)

    # Predict
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        confidence, predicted_class = torch.max(probs, dim=1)

    confidence_score = confidence.item()
    predicted_class_id = predicted_class.item()
    
    # Get intent
    intent = label_encoder.inverse_transform([predicted_class_id])[0]
    
    # Check if confident
    is_confident = confidence_score >= THRESHOLD
    
    # If not confident, treat as unknown
    if not is_confident:
        intent = "unknown"
    
    # Get random response for this intent
    response = random.choice(RESPONSES.get(intent, RESPONSES["unknown"]))
    
    # Log for debugging
    print(f"📝 Input: '{request.text}'")
    print(f"🎯 Intent: {intent} (confidence: {confidence_score:.3f})")
    print(f"✅ Confident: {is_confident}")
    print("-" * 40)
    
    return PredictionResponse(
        intent=intent,
        confidence=confidence_score,
        response=response,
        is_confident=is_confident
    )

@app.on_event("startup")
async def startup_event():
    print("🚀 Server is starting up!")
    print(f"📊 Model is ready with {len(label_encoder.classes_)} intents")
    print(f"🌐 Chat interface: http://localhost:8000")
    print(f"📚 API docs: http://localhost:8000/docs")
    print(f"🔍 Health check: http://localhost:8000/health")

@app.on_event("shutdown")
async def shutdown_event():
    print("👋 Server is shutting down!")

# ======================
# Run with: uvicorn api:app --reload --host 0.0.0.0 --port 8000
# ======================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)