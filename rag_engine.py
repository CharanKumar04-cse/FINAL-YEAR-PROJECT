"""
RAG Engine — Retrieval-Augmented Generation pipeline.
Uses Hugging Face models (flan-t5) for generation and ChromaDB for vector storage.
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import Optional
import chromadb

logger = logging.getLogger(__name__)

# ── Globals ──────────────────────────────────────────────────────────
_embed_model = None
_gen_pipeline = None
_chroma_client = None
_collection = None

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
GEN_MODEL_NAME = "google/flan-t5-base"


# ── Model Loaders ────────────────────────────────────────────────────
def _get_embedding_model():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model ({EMBED_MODEL_NAME})...")
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        logger.info("Embedding model ready.")
    return _embed_model


def _get_gen_pipeline():
    global _gen_pipeline
    if _gen_pipeline is None:
        from transformers import pipeline
        logger.info(f"Loading generation model ({GEN_MODEL_NAME})...")
        _gen_pipeline = pipeline(
            "text2text-generation", 
            model=GEN_MODEL_NAME, 
            max_new_tokens=200, 
            temperature=0.1, 
            do_sample=True
        )
        logger.info("Generation model ready.")
    return _gen_pipeline


def _get_chroma_collection():
    global _chroma_client, _collection
    if _collection is None:
        db_path = os.getenv("INDEX_FOLDER", "chroma_db")
        os.makedirs(db_path, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=db_path)
        _collection = _chroma_client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
    return _collection


# ── Text Chunking ────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 150, overlap: int = 30) -> list[str]:
    """Sentence-aware chunking with overlap."""
    text = text.strip()
    if not text:
        return []

    sentences = re.split(r'(?<=[.!?;\n])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current_words = []
    current_count = 0

    for sentence in sentences:
        words = sentence.split()
        wc = len(words)

        if current_count + wc > chunk_size and current_words:
            chunks.append(" ".join(current_words))
            keep = min(overlap, len(current_words))
            current_words = current_words[-keep:]
            current_count = len(current_words)

        current_words.extend(words)
        current_count += wc

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


# ── Indexing ─────────────────────────────────────────────────────────
def add_document(text: str, filename: str, index_dir: str = "chroma_db"):
    collection = _get_chroma_collection()
    model = _get_embedding_model()
    
    new_chunks = chunk_text(text)
    if not new_chunks:
        return 0

    embeddings = model.encode(new_chunks, show_progress_bar=False).tolist()
    
    # Create IDs
    import uuid
    doc_id = str(uuid.uuid4())[:8]
    ids = [f"{doc_id}_{i}" for i in range(len(new_chunks))]
    metadatas = [{"file": filename} for _ in new_chunks]

    collection.add(
        documents=new_chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    logger.info(f"Indexed {len(new_chunks)} chunks from '{filename}' into ChromaDB")
    return len(new_chunks)


def remove_document(filename: str, index_dir: str = "chroma_db"):
    collection = _get_chroma_collection()
    
    # We can query and delete by metadata in Chroma
    collection.delete(where={"file": filename})
    logger.info(f"Removed '{filename}' from ChromaDB index.")


# ── Retrieval ────────────────────────────────────────────────────────
def search(query: str, top_k: int = 10, threshold: float = 0.22, final_k: int = 5) -> list[dict]:
    collection = _get_chroma_collection()
    if collection.count() == 0:
        return []

    model = _get_embedding_model()
    query_vec = model.encode([query], show_progress_bar=False).tolist()

    k = min(top_k, collection.count())
    results = collection.query(
        query_embeddings=query_vec,
        n_results=k
    )

    out = []
    for i in range(len(results["documents"][0])):
        dist = float(results["distances"][0][i]) if results["distances"] else 0.0
        # For cosine space in ChromaDB, distance is 1 - cosine_similarity
        sim = 1.0 - dist
        
        print("\n" + "="*40)
        print(f">>> FOUND MATCH! SCORE: {sim:.4f}")
        print(f">>> TEXT: {results['documents'][0][i][:200]}...")
        print("="*40 + "\n")
        
        if sim >= threshold:
            out.append({
                "text": results["documents"][0][i],
                "file": results["metadatas"][0][i]["file"],
                "similarity": sim
            })

    # Sort by similarity descending and take final_k
    out = sorted(out, key=lambda x: x["similarity"], reverse=True)[:final_k]
    return out


# ── Main Query Pipeline ──────────────────────────────────────────────
def query(question: str) -> dict:
    collection = _get_chroma_collection()
    if collection.count() == 0:
        return {
            "answer": "No documents have been uploaded yet. Please upload some study materials first!",
            "sources": [],
        }

    # Retrieve
    results = search(question)
    if not results:
        return {
            "answer": "I couldn't find relevant information. Try rephrasing or upload more materials.",
            "sources": [],
        }

    # Collect sources
    sources = list(dict.fromkeys(r["file"] for r in results))

    # Combine context
    context_parts = [r["text"] for r in results]
    combined_context = "\n\n".join(context_parts)

    # Generate answer
    answer = _generate_answer(question, combined_context)

    # If generation is too short or fails, fallback to passing context
    if not answer or len(answer.strip()) < 5:
        answer = "Based on the documents, here is the relevant context:\n\n" + "\n".join([f"> {p[:400]}..." for p in context_parts[:2]])

    return {"answer": answer, "sources": sources}


def _generate_answer(question: str, context: str) -> Optional[str]:
    """Generate answer using Hugging Face transformers pipeline."""
    try:
        generator = _get_gen_pipeline()
        
        # FLAN-T5 has a strict token limit (~512). 
        # If the prompt is too long, the pipeline truncates from the END.
        # This means the question was getting cut off, leading to irrelevant answers!
        # We must strictly limit the context to ~1200 characters (~300 tokens) to leave room for the question.
        ctx = context[:1200]
        
        prompt = (
            f"Please answer the question based only on the provided context. "
            f"If the answer is not in the context, reply 'I cannot find the answer in the documents'.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{ctx}\n\n"
            f"Answer:"
        )

        logger.info(f"Generating answer via Hugging Face model '{GEN_MODEL_NAME}'...")
        
        # DEBUG: Print the prompt to see what's being sent to the LLM
        print("\n" + "="*50)
        print(">>> PROMPT SENT TO LLM:")
        print(prompt)
        print("="*50 + "\n")

        res = generator(prompt, max_new_tokens=200, truncation=True)
        
        if res and len(res) > 0:
            answer = res[0].get("generated_text", "").strip()
            logger.info(f"Generated answer: {answer[:100]}...")
            return answer

    except Exception as e:
        logger.error(f"Generation failed: {e}")

    return None


# ── Persistence (Handled by ChromaDB mostly) ─────────────────────────
def load_index(index_dir: str = "chroma_db"):
    collection = _get_chroma_collection()
    logger.info(f"Loaded ChromaDB collection: {collection.count()} chunks.")


def get_indexed_files() -> list[str]:
    collection = _get_chroma_collection()
    if collection.count() == 0:
        return []
    res = collection.get(include=["metadatas"])
    if not res or not res["metadatas"]:
        return []
    return list(set(m["file"] for m in res["metadatas"] if m and "file" in m))


def get_stats() -> dict:
    collection = _get_chroma_collection()
    num_chunks = collection.count()
    indexed_files = get_indexed_files()
    return {
        "total_chunks": num_chunks,
        "total_vectors": num_chunks,
        "indexed_files": indexed_files,
        "num_files": len(indexed_files),
    }
