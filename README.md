# BankAssist - AI Banking Chatbot

BankAssist is an AI-powered banking chatbot that answers customer queries on accounts, loans, cards, investments, and FAQs. It combines semantic search and language models to provide context-aware responses.
- **Language Model (CPU):** DistilGPT2 (82M params, ~500MB)  
  → 60% faster than GPT-2, optimized for CPU, ~1–2GB RAM usage  
- **Semantic Search:** all-MiniLM-L6-v2 (384-dim embeddings)  
  → Finds relevant info from a structured JSON knowledge base  
- **Knowledge Base:** Banking products, terms, and procedures in JSON  
- **Performance:** 1–3s response time, runs on CPU with 8GB+ RAM

For more advanced use, a GPU version using Zephyr-7b-beta (7B params) provides higher accuracy and context but requires 16GB+ GPU VRAM.

---

### ✨ Features
- Natural language understanding  
- Semantic search with Sentence Transformers  
- Web UI with Streamlit  
- REST API with FastAPI  
- Local or cloud deployment (Heroku / Hugging Face Spaces)  

---

### 🛠 Tech Stack
- **Backend:** FastAPI, Uvicorn  
- **Frontend:** Streamlit  
- **AI Model (CPU):** DistilGPT2 (HuggingFace Transformers)  
- **AI Model (GPU Alternative):** Zephyr-7b-beta (7B params)  
- **Semantic Search:** Sentence Transformers (all-MiniLM-L6-v2)  
- **Framework:** LangChain (LLM orchestration & pipelines)  
- **Vector Database:** ChromaDB (semantic similarity search)  
- **Additional Libraries:** Transformers, Accelerate, Torch, Pydantic  


---

### ⚙️ How It Works
This implementation uses a hybrid approach:  

- **Semantic Search:** User queries are matched against the knowledge base using cosine similarity  
- **Contextual Response Generation:** The DistilGPT2 model generates responses based on retrieved context  
- **Smart Fallbacks:** Rule-based responses when the model produces low-quality outputs  
- **Direct Handling:** Pre-defined responses for common queries like greetings and capability questions  

---

### 📂 Project Structure:

```bash
BankAssist/
├── data/
│   └── knowledge_base.json    # Banking knowledge database
├── src/
│   ├── __init__.py
│   ├── chatbot.py             # CPU-optimized chatbot
│   ├── chatbot1.py            # GPU-optimized chatbot
│   └── knowledge_base.py      # Semantic search implementation
├── app.py                     # FastAPI backend
├── frontend.py                # Streamlit frontend
├── test_chatbot.py            # Testing script
├── requirements.txt           # Dependencies
└── README.md
```


### 🚀 Installation

```bash
# clone repo
git clone https://github.com/poorviBiradar17/BankAssist.git
cd BankAssist

# create virtual environment
python -m venv venv  

# activate venv
venv\Scripts\activate  

# install dependencies
pip install -r requirements.txt
```

### ▶️ How to Run:

Backend (FastAPI)
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```
Frontend (Streamlit)

Open a new terminal:
```bash
streamlit run frontend.py
```
Then open in browser:
👉 http://localhost:8501

### 💡 Usage:  
Ask about accounts, loans, cards, FDs, etc.  
The bot retrieves relevant context from the knowledge base and answers.  
If it doesn’t know, it suggests connecting to a human agent.  
  
### ⚡ Model Options:  
src/chatbot.py (CPU) → DistilGPT2 (lightweight, fast, good for demos).  
src/chatbot1.py (GPU) → Larger models (7B+), better quality, needs ~16GB+ VRAM.  
  
### Switch in app.py:  
#### CPU version:  
```bash
from src.chatbot import BankChatbot
```  
#### GPU version:  
```bash
from src.chatbot1 import BankChatbot
```  

### 🎯 Customization:  
Update data/knowledge_base.json with your content.  
Adjust model parameters in chatbot.py or chatbot1.py.  
Extend the Streamlit UI in frontend.py. 
