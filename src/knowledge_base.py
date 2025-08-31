from sentence_transformers import SentenceTransformer, util
import json
from typing import List, Dict

class KnowledgeBase:
    def __init__(self, json_file_path: str):
        # Load the knowledge base data
        with open(json_file_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        # Use a small and fast model for embeddings
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Create embeddings for all our knowledge texts
        self.knowledge_texts = [item["information"] for item in self.data]
        self.knowledge_embeddings = self.model.encode(self.knowledge_texts, convert_to_tensor=True)

    def search(self, query: str, top_k: int = 2) -> List[Dict]:
        """Search the knowledge base for the most relevant information."""
        # Skip search for very short queries that are likely greetings
        if len(query.strip()) < 3:
            return []
        
        # Encode the user's query
        query_embedding = self.model.encode(query, convert_to_tensor=True)
        
        # Find the most similar knowledge entries
        cos_scores = util.cos_sim(query_embedding, self.knowledge_embeddings)[0]
        top_results = cos_scores.topk(min(top_k, len(cos_scores)))
        
        # Only return results with a minimum similarity score
        min_score = 0.2
        results = []
        for score, idx in zip(top_results[0], top_results[1]):
            if score > min_score:
                result_item = self.data[int(idx)]
                results.append({
                    "information": result_item["information"],
                    "product": result_item["product"],
                    "score": score.item()
                })
        
        return results

# Example usage for testing:
if __name__ == "__main__":
    kb = KnowledgeBase("../data/knowledge_base.json")
    test_query = "What is the interest rate for a fixed deposit?"
    results = kb.search(test_query)
    print("Top results for:", test_query)
    for res in results:
        print(f"- {res['information']} (Score: {res['score']:.4f})")