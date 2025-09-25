from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document
import os

# Load environment variables (make sure your .env contains GOOGLE_API_KEY)
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Create LangChain documents for IPL players
docs = [
    Document(
        page_content='Virat Kohli is one of the most successful and consistent batsmen in IPL history. Known for his aggressive batting style and fitness, he has led the Royal Challengers Bangalore in multiple seasons.',
        metadata={'team': 'Royal Challengers Bangalore'}
    ),
    Document(
        page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles. He's known for his calm demeanor and ability to play big innings under pressure.",
        metadata={"team": "Mumbai Indians"}
    ),
    Document(
        page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL titles. His finishing skills, wicketkeeping, and leadership are legendary.",
        metadata={"team": "Chennai Super Kings"}
    ),
    Document(
        page_content="Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. Playing for Mumbai Indians, he is known for his yorkers and death-over expertise.",
        metadata={"team": "Mumbai Indians"}
    ),
    Document(
        page_content="Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. Representing Chennai Super Kings, his quick fielding and match-winning performances make him a key player.",
        metadata={"team": "Chennai Super Kings"}
    )
]

print("hii")

# Create vector store
vector_store = Chroma(
    embedding_function=GoogleGenerativeAIEmbeddings(model="models/embedding-001"),
    persist_directory='my_chroma_db',  # Auto-persisted!
    collection_name='sample'
)

print(vector_store)
print("start")

# Add documents (returns list of doc ids)
doc_ids = vector_store.add_documents(docs)
print(":white_check_mark: Documents added:", doc_ids)

# Retrieve data, including stored embeddings
stored_data = vector_store.get(include=['embeddings', 'documents', 'metadatas'])

# Display all stored documents and their embeddings
for idx, (doc, emb, meta) in enumerate(zip(
        stored_data['documents'], 
        stored_data['embeddings'], 
        stored_data['metadatas'])):
    print(f"\n{idx+1}. Content: {doc}")
    print(f"   Embedding preview: {emb[:5]}...")  # Typically these are long vectors
    print(f"   Metadata: {meta}")

print("\n:package: Stored Data in Vector DB:")
for i, doc in enumerate(stored_data['documents']):
    print(f"{i+1}. {doc} | Metadata: {stored_data['metadatas'][i]}")

# Perform a similarity search
results = vector_store.similarity_search(
    query='Who among these are bowler?',
    k=2
)

print("\n:small_blue_diamond: Similarity Search Results:")
for res in results:
    print(res.page_content)

# Similarity search with scores
scores = vector_store.similarity_search_with_score(
    query='Who among these are bowler?',
    k=2
)
print("\n:small_blue_diamond: Similarity Search With Score Results:")
for res, score in scores:
    print(f"Score: {score:.4f} | Content: {res.page_content}")

# Metadata filtering example: Get docs for 'Chennai Super Kings'
filtered = vector_store.similarity_search_with_score(
    query="",
    filter={'team': 'Chennai Super Kings'}
)
print(f"\n:star: Documents from Chennai Super Kings:")
for res, score in filtered:
    print(f"Score: {score:.4f} | Content: {res.page_content}")