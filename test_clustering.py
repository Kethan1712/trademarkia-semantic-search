from app.data_loader import load_documents
from app.embedding_model import load_embedding_model, generate_embeddings
from app.clustering import perform_fuzzy_clustering


docs, labels = load_documents("data/20_newsgroups")

docs = docs[:500]   # use subset for faster testing

print("Loading embedding model...")
model = load_embedding_model()

print("Generating embeddings...")
embeddings = generate_embeddings(model, docs)

print("Running fuzzy clustering...")

gmm, probs = perform_fuzzy_clustering(embeddings, n_clusters=10)

print("Cluster probability shape:", probs.shape)

print("Example cluster distribution for first document:")
print(probs[0])