from app.embedding_model import load_embedding_model
from app.semantic_cache import SemanticCache


# load embedding model
model = load_embedding_model()

# create cache
cache = SemanticCache(similarity_threshold=0.85)


def process_query(query):

    query_embedding = model.encode(query)

    entry, sim = cache.search(query_embedding)

    if entry:
        print("\nCACHE HIT")
        print("Matched query:", entry["query"])
        print("Similarity:", sim)
        print("Result:", entry["result"])
        return

    print("\nCACHE MISS")

    # simulate result (normally we would search the vector DB)
    result = "Simulated search result"

    dominant_cluster = 0

    cache.add(query, query_embedding, result, dominant_cluster)

    print("Stored query in cache")


queries = [
    "What is artificial intelligence?",
    "Explain AI",
    "Tell me about space missions",
    "Explain artificial intelligence"
]


for q in queries:
    print("\nQuery:", q)
    process_query(q)


print("\nCache Stats:", cache.stats())