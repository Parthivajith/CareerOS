
from langchain_ollama import ChatOllama

# 1. Create the model interface
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

# 2. Send a message to the model
response = llm.invoke(
    "Explain what an AI agent is in three points."
)

# 3. Display the response
print(response.content)
