
from embeddings import get_embedding_model

embeddings = get_embedding_model()

text = "Machine Learning is a subset of AI."

vector = embeddings.embed_query(text)

print("Embedding generated successfully!")

print("Vector:", vector)

print("Vector dimensions:", len(vector))
