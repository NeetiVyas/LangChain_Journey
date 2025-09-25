from dotenv import load_dotenv
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph import graph
from graph import create_chat_graph
import speech_recognition as sr
import google.generativeai as genai
import tempfile
from gtts import gTTS
from langgraph.checkpoint.mongodb import MongoDBSaver
import asyncio
import os

load_dotenv()

MONGODB_URI = "mongodb://localhost:27017"
config = {"configurable": {"thread_id": "1"}}


# obtain audio from the microphone
def main():
    with MongoDBSaver.from_conn_string(MONGODB_URI, db_name="admin", collection_name="langgraph_checkpoints") as checkpointer:
        graph_with_mongo = create_chat_graph(checkpointer=checkpointer)
        r = sr.Recognizer()
        with sr.Microphone() as source:
            r.adjust_for_ambient_noise(source)
            r.pause_threshold = 4

            while True:
                print("say something")
                audio = r.listen(source)

                print("Processing audio...")
                sst = r.recognize_sphinx(audio)

                print("You said ", sst)

                for event in graph_with_mongo.stream({ "messages": [{"role": "user", "content": sst}] }, config, stream_mode="values"):
                    if "messages" in event:
                            event["messages"][-1].pretty_print()

'''
async def speak(text: str):
     await asyncio.to_thread(generate_and_play_audio, text)


def generate_and_play_audio(text: str):
     language = 'en'
     sound = gTTS(text=text, lang=language, slow=False)
     sound.save("aivoice.mp3")
     os.system("start aivoice.mp3")
'''

main()