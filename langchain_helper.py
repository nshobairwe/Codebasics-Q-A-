from langchain.vectorstores import FAISS
from langchain.document_loaders.csv_loader import CSVLoader
from langchain.llms import Ollama
import os
import requests

from dotenv import load_dotenv
load_dotenv()  # take environment variables from .env (especially openai api key)

vectordb_file_path = "faiss_index"
ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
ollama_embedding_model = os.getenv("OLLAMA_EMBED_MODEL", "all-minilm:latest")
llm = Ollama(model=ollama_model, base_url=ollama_base_url)


class OllamaEmbeddings:
    def __init__(self, model, base_url):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def _embed(self, text):
        response = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["embedding"]

    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        return self._embed(text)


def get_embeddings():
    return OllamaEmbeddings(
        model=ollama_embedding_model,
        base_url=ollama_base_url,
    )

def create_vector_db():
    # Load data from FAQ sheet
    loader = CSVLoader(file_path='codebasics_faqs.csv', source_column="prompt")
    data = loader.load()
    embeddings = get_embeddings()

    # Create a FAISS instance for vector database from 'data'
    vectordb = FAISS.from_documents(documents=data,
                                    embedding=embeddings)

    # Save vector database locally
    vectordb.save_local(vectordb_file_path)


def get_qa_chain():
    embeddings = get_embeddings()
    # Load the vector database from the local folder
    vectordb = FAISS.load_local(vectordb_file_path, embeddings)

    sample_vector = embeddings.embed_query("test")
    if vectordb.index.d != len(sample_vector):
        create_vector_db()
        vectordb = FAISS.load_local(vectordb_file_path, embeddings)

    def chain(question):
        docs = vectordb.similarity_search(question, k=3)
        context = "\n\n".join(doc.page_content for doc in docs)
        prompt = f"""Given the following context and a question, generate an answer based on this context only.
In the answer, try to provide as much text as possible from the "response" section in the source document context without making many changes.
If the answer is not found in the context, state "I don't know." Do not make up an answer.

CONTEXT:
{context}

QUESTION:
{question}
"""
        try:
            response = llm(prompt)
        except Exception as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {ollama_base_url} using model "
                f"'{ollama_model}'. Make sure Ollama is running and the required "
                f"models ('{ollama_model}' and '{ollama_embedding_model}') are installed."
            ) from exc

        return {
            "result": response,
            "source_documents": docs,
        }

    return chain

if __name__ == "__main__":
    create_vector_db()
    chain = get_qa_chain()
    print(chain("Do you have javascript course?"))
