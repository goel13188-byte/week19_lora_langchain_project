
chat_history = []

def chat(user_input):
    chat_history.append(user_input)
    return "Demo chatbot response."

while True:
    q = input("You: ")
    if q.lower() == "exit":
        break
    print("Bot:", chat(q))
