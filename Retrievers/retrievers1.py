from langchain_community.retrievers import WikipediaRetriever
from langchain_core.output_parsers import StrOutputParser

retriever = WikipediaRetriever(top_k_results=2, lang="en")

query = "the geopolitical history of india and pakistan from the perspective of a chinese"

docs = retriever.invoke(query)

'''parser = StrOutputParser()

result = parser(docs)'''    # error becoz StrOutputParser expects a string input not doc object

for i, doc in enumerate(docs):
    print(f"-----Result {i+1}-----")
    print(f"Content: {doc.page_content}")
