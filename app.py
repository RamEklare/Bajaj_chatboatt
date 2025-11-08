# -------------------------
streamlit_app = r'''
import streamlit as st
import pickle
from sentence_transformers import SentenceTransformer

st.title('Bajaj AMC Factsheet RAG Chatbot (Oct 2025)')

with open('rag_pipeline_objects.pkl', 'rb') as f:
    data = pickle.load(f)

chunks = data['chunks']
index = data['index']
model = data['model']

q = st.text_input('Ask a question about the factsheet:')
if st.button('Ask') and q:
    q_emb = model.encode([q])
    D, I = index.search(q_emb, 5)
    for idx in I[0]:
        st.write(chunks[idx])
    st.info('Answers are drawn only from the factsheet content.')
'''