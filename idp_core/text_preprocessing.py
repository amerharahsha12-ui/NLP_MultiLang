import re

def clean_text(text):
    """
    Clean extracted text:
    - Remove extra symbols while preserving Arabic, English, German letters, and numbers.
    - Normalize multiple spaces.
    """
    text = re.sub(r'[^\w\s\.\,\?\!\u0600-\u06FF]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def chunk_text(text, chunk_size=300, overlap=50):
    """
    Split text into chunks of `chunk_size` words for RAG processing,
    with `overlap` words shared between neighbouring chunks to preserve context.
    """
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size.")
    words = text.split()
    step = chunk_size - overlap
    chunks = []
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + chunk_size]))
        if i + chunk_size >= len(words):
            break
    return chunks
