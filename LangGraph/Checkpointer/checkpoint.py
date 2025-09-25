from main import create_chat_graph
from dotenv import load_dotenv
from langgraph.checkpoint.mongodb import MongoDBSaver

load_dotenv()

MONGODB_URI = "mongodb://localhost:27017"
config = {"configurable": {"thread_id": "10"}}


def init():
    with MongoDBSaver.from_conn_string(MONGODB_URI, db_name="admin", collection_name="langgraph_checkpoints") as checkpointer:
        graph_with_mongo = create_chat_graph(checkpointer=checkpointer)

        while True:
            try:
                user_input = input(">> ").strip()
                if not user_input:
                    print("⚠️ Please enter something.")
                    continue

                from langchain_core.messages import HumanMessage

                state = {
                    "messages": [HumanMessage(content=user_input)]
                }

                for event in graph_with_mongo.stream(state, config, stream_mode="values"):
                    print("event\n", event) #event is dict with a key messages
                    if "messages" in event:
                        print("\n📨 Response:")
                        for msg in event["messages"]:
                            print(f"\n\n[{msg.type}] {msg.content}")  # .type is like "human" or "ai"

            except KeyError as e:
                print(f"❌ Missing expected key: {e}")
            except Exception as e:
                print(f"🚨 Error: {e}")

init()
