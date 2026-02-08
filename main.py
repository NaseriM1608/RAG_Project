import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_community.document_loaders import DirectoryLoader, UnstructuredWordDocumentLoader
from dotenv import load_dotenv
import faiss
import numpy as np
import pandas as pd
import os

load_dotenv()

embedding_model = SentenceTransformer('BAAI/bge-m3', local_files_only=False)
reranking_model = CrossEncoder('BAAI/bge-reranker-v2-m3', local_files_only=False)
FILE_PATH = 'data/books'
FAISS_PATH = 'index.bin'
METADATA_PATH = 'metadata.npz'


def load_documents():
    try:
        loader = DirectoryLoader(
            FILE_PATH,
            glob='*.docx',
            loader_cls=UnstructuredWordDocumentLoader
        )
        documents = loader.load()

        if not documents:
            raise ValueError(f"No documents found in {FILE_PATH}")

        return documents
    except Exception as e:
        raise Exception(f"Error loading documents: {str(e)}")


def split_text(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No chunks created from documents")

    return chunks


def calculate_embeddings(chunks):
    texts = [doc.page_content for doc in chunks]
    embeddings = embedding_model.encode(texts, batch_size=32, show_progress_bar=True)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    metadata = [doc.metadata for doc in chunks]

    return embeddings, texts, metadata


def save_to_faiss(embeddings, texts, metadata, index_path=FAISS_PATH, metadata_path=METADATA_PATH):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.array(embeddings, dtype=np.float32))
    faiss.write_index(index, index_path)
    np.savez(metadata_path, texts=texts, metadata=metadata)


def load_faiss(index_path=FAISS_PATH, metadata_path=METADATA_PATH):
    try:
        index = faiss.read_index(index_path)
        data = np.load(metadata_path, allow_pickle=True)
        texts = data['texts']
        metadata = data['metadata']
        return index, texts, metadata
    except Exception as e:
        raise Exception(f"Error loading index: {str(e)}")


def search(query, index, texts, metadata, number_of_results=20):
    query_embedding = embedding_model.encode(sentences=[query])
    query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
    similarity, ids = index.search(np.array(query_embedding, dtype=np.float32), number_of_results)

    texts_np = np.array(texts)
    metadata_np = np.array(metadata)

    results = pd.DataFrame(data={
        'text': texts_np[ids[0]],
        'distance': similarity[0],
        'source': metadata_np[ids[0]]
    })

    return results


def rerank(query, results, number_of_results=4):
    pairs = [[query, text] for text in results['text']]
    scores = reranking_model.predict(pairs)

    ranked_results = sorted(
        zip(results['text'], results['source'], results['distance'], scores),
        key=lambda x: x[3],
        reverse=True
    )

    final_results = pd.DataFrame([
        {
            'text': text,
            'source': source,
            'rerank_score': rerank_score
        }
        for text, source, _, rerank_score in ranked_results[:number_of_results]
    ])

    return final_results



def generate_answer(query, final_results):
    api_key = os.environ.get('API_KEY')
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY not found in environment variables")

    context = "\n\n".join([
        f"متن: {row['text']}\nمنبع: {row['source']}"
        for _, row in final_results.iterrows()
    ])

    response = requests.post(
        "https://apifreellm.com/api/v1/chat",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        },
        json={
            "message": f"""
شما یک دستیار هوشمند هستید که باید فقط بر اساس اطلاعات داده شده پاسخ دهید.

قوانین:
- فقط از اطلاعات داخل متن زمینه استفاده کن.
- اگر پاسخ در متن وجود ندارد، صادقانه بگو اطلاعات کافی موجود نیست.
- پاسخ را دقیق، منظم و کاملاً به زبان فارسی ارائه بده.
- از اضافه‌گویی و حدس زدن خودداری کن.
- منابع را ذکر کن.

متن زمینه:
{context}

سؤال:
{query}

پاسخ:
"""
        }
    )

    print(response.json())




# Main execution
if __name__ == "__main__":
    try:
        if not os.path.exists(FAISS_PATH) or not os.path.exists(METADATA_PATH):
            print("Creating new FAISS index...")
            documents = load_documents()
            chunks = split_text(documents)
            embeddings, texts, metadata = calculate_embeddings(chunks)
            save_to_faiss(embeddings, texts, metadata)
            index = faiss.read_index(FAISS_PATH)
            print(f"Index created with {len(texts)} chunks")
        else:
            print("Loading existing FAISS index...")
            index, texts, metadata = load_faiss()
            print(f"Index loaded with {len(texts)} chunks")

        while(True):
            query = input("ورودی:")

            if not query.strip():
                raise ValueError("Query cannot be empty")

            print("Searching...")
            results = search(query, index, texts, metadata, number_of_results=60)
            print(f"Retrieved {len(results)} candidates")

            print("Reranking...")
            final_results = rerank(query, results, number_of_results=8)
            print(f"Reranked to top {len(final_results)} results")

            print("Generating answer...")
            generate_answer(query, results)


    except Exception as e:
        print(f"Error: {str(e)}")