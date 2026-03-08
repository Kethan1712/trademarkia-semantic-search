from app.data_loader import load_documents

docs, labels = load_documents("data/20_newsgroups")

print("Total documents:", len(docs))
print("Total labels:", len(labels))

print("\nFirst category:", labels[0])
print("\nFirst document preview:\n")
print(docs[0][:400])