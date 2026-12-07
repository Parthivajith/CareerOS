
import requests

# Ollama API endpoint
url = "http://localhost:11434/api/chat"

# Data we want to send to the LLM
payload = {
    "model": "qwen2.5:3b",
    "messages": [
        {
            "role": "user",
            "content": input("Ask CareerOS anything: ")
        }
    ],
    "stream": False
}

# Send the HTTP POST request
response = requests.post(url, json=payload, timeout=120)

# Check whether the request succeeded
response.raise_for_status()

# Convert the response into Python dictionary
result = response.json()

# Extract and display the LLM's answer
answer = result["message"]["content"]

print("\nQwen's response:\n")
print(answer)
