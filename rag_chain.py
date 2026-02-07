from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

documents = [
    "Final exam carries 60 marks.",
    "Internal assessment carries 40 marks.",
    "Attendance is mandatory for eligibility."
]

model = SentenceTransformer("all-MiniLM-L6-v2")

doc_embeddings = model.encode(documents)

query = "How many marks is the final exam?"
query_embedding = model.encode([query])

scores = cosine_similarity(query_embedding, doc_embeddings)
best_match = np.argmax(scores)

print(documents[best_match])
