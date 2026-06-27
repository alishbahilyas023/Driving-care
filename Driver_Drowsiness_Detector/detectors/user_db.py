import chromadb
import numpy as np
import os
from datetime import datetime


class UserDatabase:
    def __init__(self, db_path="user_db"):
        self.db_path = db_path
        os.makedirs(db_path, exist_ok=True)
        
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name="users",
            metadata={"hnsw:space": "cosine"}
        )
        
        self.similarity_threshold = 0.75
        self.current_user = "Unknown"

    def add_user(self, name, embedding):
        embedding_list = embedding.tolist()
        
        existing_ids = self.collection.get()["ids"]
        user_count = len(existing_ids)
        
        user_id = f"user_{user_count}_{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.collection.add(
            ids=user_id,
            embeddings=[embedding_list],
            metadatas=[{"name": name, "timestamp": datetime.now().isoformat()}]
        )
        
        return f"User '{name}' registered successfully"

    def identify_user(self, embedding):
        embedding_list = embedding.tolist()
        
        results = self.collection.query(
            query_embeddings=[embedding_list],
            n_results=1
        )
        
        if (results and 
            results.get("distances") and 
            results["distances"] and 
            results["distances"][0] and
            results.get("metadatas") and
            results["metadatas"] and
            results["metadatas"][0]):
            
            distance = results["distances"][0][0]
            similarity = 1 - distance
            
            if similarity >= self.similarity_threshold:
                user_name = results["metadatas"][0][0]["name"]
                self.current_user = user_name
                return user_name, similarity
        
        self.current_user = "Unknown"
        return "Unknown", 0.0

    def get_current_user(self):
        return self.current_user

    def list_users(self):
        results = self.collection.get()
        if results and results.get("metadatas"):
            return [meta["name"] for meta in results["metadatas"]]
        return []

    def delete_all_users(self):
        results = self.collection.get()
        if results and results.get("ids") and results["ids"]:
            self.collection.delete(ids=results["ids"])
        self.current_user = "Unknown"
        return "All users deleted"
