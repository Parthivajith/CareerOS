
import requests

url = "http://localhost:11434/api/chat"

# Conversation history
messages = [
    {
        "role": "system",
        "content": "You are CareerOS, a helpful AI career assistant. Give clear and practical advice."
    }
]

print("CareerOS is ready! Type 'exit' to quit.\n")

while True:

    # Get user input
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("CareerOS: Goodbye!")
        break

    # Add user message to conversation
    messages.append({
        "role": "user",
        "content": user_input
    })

    # Send entire conversation to Ollama
    payload = {
        "model": "qwen2.5:3b",
        "messages": messages,
        "stream": False
    }

    response = requests.post(url, json=payload, timeout=120)
    response.raise_for_status()

    result = response.json()

    # Extract assistant response
    assistant_reply = result["message"]["content"]

    print("\nCareerOS:", assistant_reply, "\n")

    # Add assistant response to conversation
    messages.append({
        "role": "assistant",
        "content": assistant_reply
    })
