from app.data_loader import load_documents
from app.embedding_model import load_embedding_model, generate_embeddings


docs, labels = load_documents("data/20_newsgroups")

# Use smaller subset first to test
docs = docs[:200]

print("Loading embedding model...")

model = load_embedding_model()

print("Generating embeddings...")

embeddings = generate_embeddings(model, docs)

print("\nEmbedding shape:", embeddings.shape)