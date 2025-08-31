from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
try:
    from src.chatbot import BankChatbot
except ImportError:
    from chatbot import BankChatbot

# Initialize the app and the chatbot
app = FastAPI(title="BankAssist API")

# This is important for the frontend to communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development only. Change for production.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the chatbot
chatbot = BankChatbot("data/knowledge_base.json")

# Define what a chat message looks like
class ChatRequest(BaseModel):
    message: str

@app.get("/")
def read_root():
    return {"message": "BankAssist API is running!"}

@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        print(f"Received: {request.message}")  # For debugging
        response = chatbot.get_response(request.message)
        print(f"Responding: {response}")  # For debugging
        return {"response": response}
    except Exception as e:
        print(f"Error in chat endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

# To run: uvicorn app:app --reload --host 0.0.0.0 --port 8000