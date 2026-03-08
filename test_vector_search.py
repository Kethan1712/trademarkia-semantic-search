from app.data_loader import load_documents
from app.embedding_model import load_embedding_model, generate_embeddings
from app.vector_store import create_vector_index, search_similar


docs, labels = load_documents("data/20_newsgroups")

# smaller subset for testing
docs = docs[:500]

print("Loading embedding model...")
model = load_embedding_model()

print("Generating embeddings...")
embeddings = generate_embeddings(model, docs)

print("Creating vector index...")
index = create_vector_index(embeddings)

print("Testing similarity search...")

query_vector = embeddings[0].reshape(1, -1)

distances, indices = search_similar(index, query_vector)

print("Similar documents:", indices)