cat > README.md << 'EOF'
# 🎓 FastAPI Transformer Chatbot - IELTS Assistant

An intelligent chatbot that helps users prepare for the IELTS exam using Transformer models (DistilBERT) and FastAPI.

## 🚀 Features

- **Grammar Check**: Helps users correct grammar mistakes
- **Writing Tasks**: Provides IELTS-style writing prompts
- **Speaking Practice**: Offers speaking topics and practice
- **Intent Recognition**: DistilBERT for accurate intent classification
- **Unknown Intent Handling**: Detects off-topic queries

## 🛠️ Tech Stack

- **Backend**: FastAPI
- **Frontend**: HTML, CSS, JavaScript
- **ML Model**: DistilBERT (Hugging Face)
- **Framework**: PyTorch

## 📁 Project Structure
fastapi-transformer-chatbot/
├── api.py # FastAPI backend
├── requirements.txt # Python dependencies
├── .gitignore # Git ignore file
├── README.md # Documentation
├── static/
│ └── index.html # Chat interface
└── ielts_bot_model_retrained/ # Trained model (not in git)
├── config.json
├── model.safetensors
└── label_encoder.pkl
