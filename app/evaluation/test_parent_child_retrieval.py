from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore

embedding_service = EmbeddingService()
vector_store = VectorStore()

question = "How many annual leave days can employees carry forward?"

# Generate query embedding
query_embedding = embedding_service.generate_embedding(question)

# Search child embeddings and retrieve parent content
results = vector_store.search_parent_child(
    query_embedding=query_embedding,
    top_k=5
)

for result in results:
    print("\nParent ID:", result["parent_id"])
    print("Child ID:", result["child_id"])
    print("Similarity:", result["similarity"])
    print("Source:", result["source"])
    print("Parent content:", result["content"])