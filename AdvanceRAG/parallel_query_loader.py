from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

pdf_path = Path(__file__).parent/"LangChainNotes.pdf"
loader = PyPDFLoader(file_path=pdf_path)
doc = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

split_doc = text_splitter.split_documents(documents=doc)

embedding = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001"
)

vector_store = QdrantVectorStore.from_documents(
    url="http://localhost:6333",
    embedding=embedding,
    documents=[],
    collection_name='learn_langchain'
)
vector_store.add_documents(documents=split_doc)

print("Executing")
retriever = QdrantVectorStore.from_existing_collection(
        collection_name='learn_langchain',
        embedding=embedding,
        url="http://localhost:6333"
    )


def retrieve(query: str) -> str:
    
    print("Retrieve called")
    relevant_chunk = retriever.similarity_search(query=query)

    seen = set()
    unique = []

    for doc in relevant_chunk:
        content = doc.page_content.strip()
        page = doc.metadata.get("page")
        key = (page, content)
        if key not in seen:
            seen.add(key)
            unique.append(doc)

    formatted = []
   
    for doc in unique:
        snippet = f"[Page {doc.metadata.get('page')}] \n {doc.page_content}"
        formatted.append(snippet)

    context = '\n\n'.join(formatted)
    return context





