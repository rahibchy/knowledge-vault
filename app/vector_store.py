from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document as LangChainDocument

def create_embedding_model() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

def create_vector_store():
    embeddings = create_embedding_model()

    vector_store = Chroma(
        collection_name="knowledge_vault",
        embedding_function=embeddings,
        persist_directory="vector_db",
    )

    return vector_store

def create_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )

def add_documents_to_vector_store(
    texts: list[str],
) -> None:
    vector_store = create_vector_store()

    splitter = create_text_splitter()

    documents = [
        LangChainDocument(page_content=text)
        for text in texts
    ]

    chunks = splitter.split_documents(documents)

    vector_store.add_documents(chunks)

def create_retriever():
    vector_store = create_vector_store()

    return vector_store.as_retriever(
        search_kwargs={
            "k": 3
        }
    )