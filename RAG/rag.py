from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

# Step 1a - Indexing (Document Ingestion)
video_id = "Gfr50f6ZBvo"  # only the ID, not full URL
yt_api = YouTubeTranscriptApi()
try:
    transcript_list = YouTubeTranscriptApi().list(video_id).find_transcript(["en",]).fetch(preserve_formatting=True)
    print(transcript_list)
    print('\n\n')
    # Flatten it to plain text
    transcript = ' '.join(chunk.text for chunk in transcript_list)
    # print(transcript)
    print('\n\n')
except TranscriptsDisabled:
    print("No captions available for this video.")



# Step 1b - Indexing (Text Splitting)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.create_documents([transcript])
len(chunks)
print(chunks[100])

# Step 1c & 1d - Indexing (Embedding Generation and Storing in Vector Store)

embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
vector_store = FAISS.from_documents(chunks, embeddings)
print(vector_store.index_to_docstore_id)

# Step-2 Retrieval
retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k': 4})
print(retriever.invoke('What is deepmind?'))

# Step 3 - Augmentation
llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro")
prompt = PromptTemplate(
    template="""
    You are a helpfull assistant. 
    Answer only from the provided transcript context .
    If the context is not sufficient just say , I don't know
    {context}
    Question: {question}
    """,
    
    input_variables=['context', 'question']
)

question = "is the topic of nuclear fusion discussed in this video? if yes then what was discussed"
retrieved_docs = retriever.invoke(question)
print(retrieved_docs)
print('\n\n')

context_text = '\n\n'.join(doc.page_content for doc in retrieved_docs)
print(context_text)
print('\n\n')

final_prompt = prompt.invoke({'context': context_text, 'question': question})
print(final_prompt)
print('\n\n')

# Step 4 - Generation
answer = llm.invoke(final_prompt)
print(answer.content)
print('\n\n')


