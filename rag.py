import os
import re
import numpy as np
import faiss
from dotenv import load_dotenv
import google.generativeai as genai
from sentence_transformers import SentenceTransformer

# -------------------- Load Environment --------------------
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("لم يتم العثور على GOOGLE_API_KEY في ملف .env")

genai.configure(api_key=api_key)

# -------------------- Load Gemini Model --------------------
try:
    llm = genai.GenerativeModel("gemini-2.5-flash")
except Exception as e:
    raise ValueError(f"خطأ في تحميل الموديل: {e}")

# -------------------- Load Embedding Model --------------------
embed_model = SentenceTransformer("intfloat/multilingual-e5-small")

# -------------------- Load Data --------------------
with open("arabic.txt", "r", encoding="utf-8") as f:
    full_text = f.read().strip()

# -------------------- Semantic Chunking --------------------
def semantic_chunk_text(text, model, threshold=0.90, max_chunk_size=500):
    
    sentences = re.split(r'(?<=[.!؟]) +', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if len(sentences) == 0:
        return []

    sentence_embeddings = model.encode(
        sentences,
        normalize_embeddings=True
    )

    chunks = []
    current_chunk = sentences[0]

    for i in range(1, len(sentences)):
        similarity = np.dot(sentence_embeddings[i - 1], sentence_embeddings[i])

        if similarity > threshold and len(current_chunk.split()) < max_chunk_size:
            current_chunk += " " + sentences[i]
        else:
            chunks.append(current_chunk)
            current_chunk = sentences[i]

    chunks.append(current_chunk)
    return chunks

# Create semantic chunks
chunks = semantic_chunk_text(full_text, embed_model)
print(f"إجمالي عدد الـ semantic chunks: {len(chunks)}")

# -------------------- Create Embeddings for Chunks --------------------
prepared_chunks = [f"passage: {c}" for c in chunks]

embeddings = embed_model.encode(
    prepared_chunks,
    normalize_embeddings=True,
    show_progress_bar=True
)

embeddings = np.array(embeddings).astype("float32")

# -------------------- Build FAISS Index --------------------
dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

# -------------------- Retrieve Function --------------------
def retrieve(query, top_k=3):
    q_emb = embed_model.encode(
        [f"query: {query}"],
        normalize_embeddings=True
    )
    q_emb = np.array(q_emb).astype("float32")

    scores, ids = index.search(q_emb, top_k)

    valid_ids = [i for i in ids[0] if 0 <= i < len(chunks)]
    results = [chunks[i] for i in valid_ids]

    return results, valid_ids

# -------------------- RAG Answer --------------------
def rag_answer(question):
    context_chunks, used_ids = retrieve(question, top_k=3)
    context = "\n\n".join(context_chunks)

    prompt = f"""
أنت مساعد ذكي. أجب عن السؤال اعتمادًا فقط على النص التالي.
إذا لم تجد الإجابة في النص، قل: "غير مذكور في النص".

النص:
{context}

السؤال:
{question}

الإجابة:
"""

    try:
        response = llm.generate_content(prompt)
        return response.text.strip(), context_chunks, used_ids
    except Exception as e:
        return f"خطأ في الاتصال بالموديل: {e}", context_chunks, used_ids

# -------------------- Chat Loop --------------------
print("نظام RAG جاهز")

while True:
    q = input("اسألي سؤال (أو exit): ").strip()

    if q.lower() == "exit":
        break

    if not q:
        continue

    ans, used_chunks, used_ids = rag_answer(q)

    print("\nالإجابة:")
    print(ans)

    print("\nالـ chunks المستخدمة:")
    for idx, c in zip(used_ids, used_chunks):
        print(f"\nChunk {idx}:\n{c}")
