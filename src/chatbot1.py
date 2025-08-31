from langchain.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.schema import HumanMessage, SystemMessage
from langchain.chains import LLMChain
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
try:
    # This works when running as part of the package (e.g., from app.py)
    from .knowledge_base import KnowledgeBase
except ImportError:
    # This works when running this file directly
    from knowledge_base import KnowledgeBase
import torch

class BankChatbot:
    def __init__(self, knowledge_base_path: str):
        self.kb = KnowledgeBase(knowledge_base_path)
        self.setup_llm()
        self.setup_prompt_template()

    def setup_llm(self):
        """Initialize our free LLM from Hugging Face."""
        model_name = "HuggingFaceH4/zephyr-7b-beta"

        # Load the tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name,
                                                    torch_dtype=torch.bfloat16,
                                                    device_map="auto")

        # Create a text generation pipeline
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=256, # Limits response length for speed
            do_sample=True,
            temperature=0.7,
            top_p=0.95
        )

        # Wrap it for LangChain
        self.llm = HuggingFacePipeline(pipeline=pipe)

    def setup_prompt_template(self):
        """Define how we talk to the LLM."""
        template = """
        <|system|>
        You are BankAssist, a helpful, accurate, and professional AI assistant for a bank.
        Your primary goal is to answer the user's question based STRICTLY on the context provided below.
        If the answer is not in the context, politely say you don't know and offer to connect them to a human agent.
        Do not hallucinate or make up information. Be concise and friendly.

        Context Information:
        {context}</s>
        <|user|>
        {question}</s>
        <|assistant|>
        """

        self.prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=template
        )
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt)

    def get_response(self, user_input: str) -> str:
        """The main function: get a user question, return an AI answer."""
        # 1. Search our knowledge base for relevant info
        search_results = self.kb.search(user_input)
        context = "\n".join([res['information'] for res in search_results])

        # 2. If we found relevant context, use the LLM to form a nice answer.
        if context:
            response = self.chain.run(context=context, question=user_input)
            return response
        else:
            # 3. If no context found, give a default response.
            return "I'm not sure about that. Would you like me to connect you to a human banking expert for help?"

# For testing
if __name__ == "__main__":
    chatbot = BankChatbot("../data/knowledge_base.json")
    test_question = "How do I open a savings account?"
    print(f"Q: {test_question}")
    print(f"A: {chatbot.get_response(test_question)}")