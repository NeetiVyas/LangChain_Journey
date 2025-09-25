from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

model = genai.GenerativeModel("gemini-2.5-pro")
chat = model.start_chat()

system_prompt = (
    """
    You are a productivity assistant, that help user plan their day and work more efficiently .
    You need to organise different task of user into different and manageable time slots so that 
    user can stay productive and complete all task in a day .
    Be concise, friendly and helpfull.
    Return response in a proper format , arrange all task with time in a 
    bullet point fashion so that it becomes readable and understable .
    """
)

messages = [system_prompt]

EXIT_COMMANDS = {'exit', 'quit', 'stop', 'close'}
exit_instructions = ("Note-> type 'exit', 'quit', 'close', 'stop' to end the chat")

print("Welcome, Productivity Assistant is here to make ur life easier\n\n):")
print(f"{exit_instructions}")

while True:
    user_input = input("\n How can I help you ?").strip()
    if user_input.lower() in EXIT_COMMANDS:
        print("\nGoodbye! Stay Positive, Stay Productive.")
        break
  
    try:
        response = chat.send_message(user_input)
        print(f"\nAssistant: {response.text}\n")
    except Exception as e:
        print(f"Something went wrong {e}")
