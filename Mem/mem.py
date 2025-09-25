from mem0 import Memory
from dotenv import load_dotenv
from neo4j import GraphDatabase
import os
from qdrant_client import QdrantClient

load_dotenv()

QUADRANT_HOST = "localhost"

client = QdrantClient(host="localhost", port=6333)  # ya tumhara cloud host

collection_name = "mem0"  # Mem0 ka default collection name

if client.collection_exists(collection_name):
    client.delete_collection(collection_name)
    print(f"Deleted old collection: {collection_name}")


NEO4J_URL = os.getenv("NEO4J_URL")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

with GraphDatabase.driver(NEO4J_URL, auth=(NEO4J_USERNAME, NEO4J_PASSWORD)) as driver:
    driver.verify_connectivity()
    print("✅ Connected to Neo4j AuraDB successfully!")


# -- mem0 Configuration --
config = {
    'version': 'v1.1',
    'embedder': {
        'provider': 'huggingface',
        'config': {
            'model': 'sentence-transformers/all-MiniLM-L6-v2',
        }
    },
    'vector_store': {
        'provider': 'qdrant',
        'config': {
            'host': QUADRANT_HOST,
            'port': 6333
        }
    },
    'llm': {
        'provider': 'together',
        'config': {
            'model': 'mistralai/Mistral-7B-Instruct-v0.2'
        }
    },
    'graph_store': {
        'provider': 'neo4j',
        'config': {
            'url': NEO4J_URL,
            'username': NEO4J_USERNAME,
            'password': NEO4J_PASSWORD
        }
    }
}

mem_client = Memory.from_config(config)
print("Memory config initialized\n")

def chat(message):

    mem_result = mem_client.search(query=message, user_id='p123')
    print(mem_result)
    memories = '\n'.join([m['memory'] for m in mem_result.get('results')])

    system_prompt = f"""You are a memory aware fact extraction agent,
    designed to analyze inputs, extract structured knowledge,
    and maintain optimized memory.
    Tone: Professional, analytical, focused.

    Memory:
    {memories}
    """

    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': message}
    ]

    llm = config['llm']['config']['llm']
    response = llm.invoke(messages)

    messages.append({'role': 'assistant', 'content': response})
    return response


while True:
    message = input(">> ")
    print("BOT: ", chat(message=message))
