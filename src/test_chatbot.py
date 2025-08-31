import sys
import os

# Add the 'src' directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from chatbot import BankChatbot

# Test the chatbot
if __name__ == "__main__":
    print("Testing BankChatbot...")
    chatbot = BankChatbot("data/knowledge_base.json")
    
    test_questions = [
        "hi",
        "How do I open a savings account?",
        "What is the interest rate for fixed deposit?",
        "How to block a lost debit card?",
        "What can you help me with?"
    ]
    
    for question in test_questions:
        print(f"\nQ: {question}")
        response = chatbot.get_response(question)
        print(f"A: {response}")
        print("-" * 50)