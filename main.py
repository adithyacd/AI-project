import numpy as np
import sqlite3
import json

class VectorStore:
    def __init__(self, db_path='vectors.db'):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Initialize the database with required tables"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Create table for storing vectors
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS vectors (
                    vector_id TEXT PRIMARY KEY,
                    vector_data TEXT  -- Store vector as JSON string
                )
            ''')
            
            # Create table for storing similarities between vectors
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS similarities (
                    vector_id1 TEXT,
                    vector_id2 TEXT,
                    similarity REAL,
                    PRIMARY KEY (vector_id1, vector_id2),
                    FOREIGN KEY (vector_id1) REFERENCES vectors(vector_id),
                    FOREIGN KEY (vector_id2) REFERENCES vectors(vector_id)
                )
            ''')
            
            conn.commit()

    def add_vector(self, vector_id, vector):
        """Add a vector to the database"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Store vector as JSON string
            vector_json = json.dumps(vector.tolist())
            cursor.execute('INSERT OR REPLACE INTO vectors (vector_id, vector_data) VALUES (?, ?)',
                         (vector_id, vector_json))
            
            # Calculate and store similarities with existing vectors
            cursor.execute('SELECT vector_id, vector_data FROM vectors WHERE vector_id != ?', (vector_id,))
            for existing_id, existing_vector_json in cursor.fetchall():
                existing_vector = np.array(json.loads(existing_vector_json))
                similarity = np.dot(vector, existing_vector) / (np.linalg.norm(vector) * np.linalg.norm(existing_vector))
                
                # Store similarity both ways (symmetric)
                cursor.execute('''
                    INSERT OR REPLACE INTO similarities (vector_id1, vector_id2, similarity)
                    VALUES (?, ?, ?)
                ''', (vector_id, existing_id, float(similarity)))
                
                cursor.execute('''
                    INSERT OR REPLACE INTO similarities (vector_id1, vector_id2, similarity)
                    VALUES (?, ?, ?)
                ''', (existing_id, vector_id, float(similarity)))
            
            conn.commit()

    def get_vector(self, vector_id):
        """Retrieve a vector from the database"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT vector_data FROM vectors WHERE vector_id = ?', (vector_id,))
            result = cursor.fetchone()
            if result:
                return np.array(json.loads(result[0]))
            return None

    def find_similar_vectors(self, query_vector, num_results=5):
        """Find similar vectors using the query vector"""
        results = []
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Get all vectors and calculate similarities
            cursor.execute('SELECT vector_id, vector_data FROM vectors')
            for vector_id, vector_json in cursor.fetchall():
                vector = np.array(json.loads(vector_json))
                similarity = np.dot(query_vector, vector) / (np.linalg.norm(query_vector) * np.linalg.norm(vector))
                results.append((vector_id, float(similarity)))
        
        # Sort by similarity in descending order
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:num_results]

    def clear_database(self):
        """Clear all data from the database (useful for testing)"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM similarities')
            cursor.execute('DELETE FROM vectors')
            conn.commit()



