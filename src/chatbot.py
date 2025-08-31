from langchain.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
try:
    from .knowledge_base import KnowledgeBase
except ImportError:
    from knowledge_base import KnowledgeBase
import torch

class BankChatbot:
    def __init__(self, knowledge_base_path: str):
        self.kb = KnowledgeBase(knowledge_base_path)
        self.setup_llm()
        self.setup_prompt_template()

    def setup_llm(self):
        """Initialize with a small model that works on CPU."""
        # Use a small model that works well on CPU
        model_name = "distilgpt2"
        
        # Load the tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        
        # Add padding token if it doesn't exist
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Create a text generation pipeline
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1
        )

        # Wrap it for LangChain
        self.llm = HuggingFacePipeline(pipeline=pipe)

    def setup_prompt_template(self):
        """Define how we talk to the LLM."""
        template = """You are BankAssist, a helpful and professional AI banking assistant.
Answer the user's question based STRICTLY on the context provided below.
If the answer is not in the context, politely say you don't know.

Context:
{context}

Question: {question}

Answer:"""
        
        self.prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=template
        )
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt)

    def get_fallback_response(self, user_input: str, search_results: list) -> str:
        """Provide a fallback response when the LLM generates poor output."""
        user_input_lower = user_input.lower()
        
        # Check for specific intent and provide canned responses
        if any(word in user_input_lower for word in ['card', 'credit', 'debit']):
            return "I can help you with information about our debit and credit cards. Our Platinum Debit Card offers 1% cashback on online spends, and our SimplyLife Credit Card has no annual fee for the first year. What specific information would you like about cards?"
        
        if any(word in user_input_lower for word in ['account', 'savings', 'current']):
            return "We offer various account types including Savings Accounts and Current Accounts. Our Standard Savings Account requires a minimum balance of ₹3000 and offers 4% annual interest. Would you like more details about a specific account type?"
        
        if any(word in user_input_lower for word in ['loan', 'borrow']):
            return "We offer personal loans from ₹50,000 to ₹15,00,000 with interest rates starting from 10.75% p.a. What specific loan information are you looking for?"
        
        # If we have search results but the LLM failed, return the most relevant one
        if search_results:
            return search_results[0]['information']
        
        # Default fallback
        return "I'm not sure I understand your question. Could you please rephrase it or ask about something else I can help with?"

    def get_response(self, user_input: str) -> str:
        """The main function: get a user question, return an AI answer."""
        try:
            # Handle greetings and simple questions directly
            user_input_lower = user_input.lower().strip()
            
            # Direct response for greetings
            if any(word in user_input_lower for word in ['hi', 'hello', 'hey', 'hola']):
                return "Hello! Welcome to XYZ Bank. I'm BankAssist, your AI assistant. How can I help you with your banking today?"
            
            # Direct response for capability questions
            if any(phrase in user_input_lower for phrase in ['what can you do', 'what do you do', 'how can you help', 'what all can you do']):
                return "I can help you with information about various banking products like savings accounts, loans, debit/credit cards, fixed deposits, and more. I can also explain banking terms and processes. What would you like to know about?"
            
            # Direct response for card-related queries
            if any(phrase in user_input_lower for phrase in ['card', 'credit card', 'debit card']):
                # Force a search for card-related information
                search_results = self.kb.search("cards")
                context = "\n".join([res['information'] for res in search_results])
                if context:
                    response = self.chain.run(context=context, question=user_input)
                    response = response.strip()
                    
                    # Check if the response is poor quality
                    if (len(response) < 15 or 
                        "http://" in response or 
                        "@" in response or 
                        "follow me" in response.lower() or
                        "visit" in response.lower() and ("http" in response or ".com" in response)):
                        
                        return self.get_fallback_response(user_input, search_results)
                    
                    return response
            
            # 1. Search our knowledge base for relevant info
            search_results = self.kb.search(user_input)
            context = "\n".join([res['information'] for res in search_results])

            # 2. If we found relevant context, use the LLM to form a nice answer.
            if context:
                response = self.chain.run(context=context, question=user_input)
                # Clean up the response
                response = response.strip()
                
                # Check if the response is poor quality
                if (len(response) < 15 or 
                    "http://" in response or 
                    "@" in response or 
                    "follow me" in response.lower() or
                    "visit" in response.lower() and ("http" in response or ".com" in response)):
                    
                    return self.get_fallback_response(user_input, search_results)
                    
                return response
            else:
                # 3. If no context found, give a default response.
                return "I'm not sure about that specific question. Would you like me to connect you to a human banking expert for help?"
        
        except Exception as e:
            print(f"Error in get_response: {str(e)}")
            return "I'm having trouble processing your request right now. Please try again in a moment."

# For testing
if __name__ == "__main__":
    chatbot = BankChatbot("../data/knowledge_base.json")
    test_question = "How do I open a savings account?"
    print(f"Q: {test_question}")
    print(f"A: {chatbot.get_response(test_question)}")