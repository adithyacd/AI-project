from main import VectorStore
import numpy as np
import os

# Create a VectorStore instance with a specific database path
DB_PATH = 'vectors.db'
# Clear existing database if it exists
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)
vector_store = VectorStore(DB_PATH)

# Define your sentences
sentences = [
    "I eat mango and i eat apple",
    "mango is my favorite fruit",
    "mango, apple, oranges are fruits",
    "fruits are good for health",
]

# Tokenization and Vocabulary Creation
vocabulary = set()
for sentence in sentences:
    tokens = sentence.lower().split()
    vocabulary.update(tokens)

# Assign unique indices to words in the vocabulary
word_to_index = {word: i for i, word in enumerate(vocabulary)}

# Vectorization and storing in database
for sentence in sentences:
    tokens = sentence.lower().split()
    vector = np.zeros(len(vocabulary))
    
    for token in tokens:
        vector[word_to_index[token]] += 1
    
    # Store the vector in the database
    vector_store.add_vector(sentence, vector)

# Searching for Similarity
query_sentence = "I am a student"
query_vector = np.zeros(len(vocabulary))
query_tokens = query_sentence.lower().split()
for token in query_tokens:
    if token in word_to_index:
        query_vector[word_to_index[token]] += 1

similar_sentences = vector_store.find_similar_vectors(query_vector, num_results=2)

# Print similar sentences
print("\nQuery Sentence:", query_sentence)
print("Similar Sentences:")
for sentence, similarity in similar_sentences:
    print(f"{sentence}: Similarity = {similarity:.4f}")

# Example of retrieving a vector from the database
print("\nRetrieving a vector from database:")
retrieved_vector = vector_store.get_vector(sentences[0])
print(f"Vector for '{sentences[0]}': {retrieved_vector}")