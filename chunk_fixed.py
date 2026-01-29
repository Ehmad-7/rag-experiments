from rag.loader import load_pdfs
from rag.chunker import clean_text
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


model = SentenceTransformer('all-MiniLM-L6-v2')

docs = load_pdfs('data')
text = clean_text(" ".join(docs))

def fixed_chunks(text,size=500):
    return [text[i:i+size] for i in range(0,len(text),size)]

chunks=fixed_chunks(text)

emb=model.encode(chunks)

query="What is this document about?"
q_emb=model.encode([query])

sims=cosine_similarity(q_emb,emb)[0]
top_idx=np.argsort(sims)[-3:][::-1]

print ('Top Chunks Fixed:\n')
for i in top_idx:
    print (chunks[i][:300],'\n---\n')