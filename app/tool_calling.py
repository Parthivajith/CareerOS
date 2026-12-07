
import requests
import json


# --------------------------------
# 1. Define our Python tool
# --------------------------------

def compare_skills(candidate_skills, required_skills):

    matched = set(candidate_skills) & set(required_skills)

    missing = set(required_skills) - set(candidate_skills)

    return {
        "matched_skills": sorted(matched),
        "missing_skills": sorted(missing)
    }


# --------------------------------
# 2. Define the available tools
# --------------------------------

tools = [
    {
        "type": "function",
        "function": {
            "name": "compare_skills",
            "description": "Compare candidate skills with job requirements and identify matched and missing skills.",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_skills": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "required_skills": {
                        "type": "array",
                        "items": {"type": "string"}
                    }
                },
                "required": [
                    "candidate_skills",
                    "required_skills"
                ]
            }
        }
    }
]


# --------------------------------
# 3. Initialise conversation
# --------------------------------

messages = [
    {
        "role": "system",
        "content": """
        You are CareerOS, an AI career assistant.

        Use the compare_skills tool whenever an exact
        comparison of candidate skills and job requirements
        is needed.

        Explain the tool results clearly to the user.
        """
    },
    {
        "role": "user",
        "content": """
        My skills are Python, SQL and React.

        A job requires Python, SQL, Docker and AWS.

        Compare my skills and explain my skill gaps.
        """
    }
]


# --------------------------------
# 4. Send tools to the LLM
# --------------------------------

url = "http://localhost:11434/api/chat"

payload = {
    "model": "qwen2.5:3b",
    "messages": messages,
    "tools": tools,
    "stream": False,
    "options": {
        "temperature": 0
    }
}

response = requests.post(url, json=payload, timeout=120)
response.raise_for_status()

result = response.json()

assistant_message = result["message"]

print("LLM response:", assistant_message)


# --------------------------------
# 5. Check whether the LLM requested a tool
# --------------------------------

tool_calls = assistant_message.get("tool_calls", [])

# Preserve the assistant's tool-call message
messages.append(assistant_message)

if not tool_calls:
    print("\nCareerOS:", assistant_message["content"])

else:

    for tool_call in tool_calls:

        function_name = tool_call["function"]["name"]

        arguments = tool_call["function"]["arguments"]

        print("\nExecuting tool:", function_name)

        # Allow only explicitly registered tools
        if function_name == "compare_skills":

            tool_result = compare_skills(**arguments)

        else:
            raise ValueError("Unknown tool requested")

        print("Tool result:", tool_result)

        # Send the result back to the LLM
        messages.append({
            "role": "tool",
            "tool_name": function_name,
            "content": json.dumps(tool_result)
        })


    # --------------------------------
    # 6. Ask LLM to generate final answer
    # --------------------------------

    final_payload = {
        "model": "qwen2.5:3b",
        "messages": messages,
        "tools": tools,
        "stream": False
    }

    final_response = requests.post(
        url,
        json=final_payload,
        timeout=120
    )

    final_response.raise_for_status()

    final_result = final_response.json()

    print("\nCareerOS final answer:\n")

    print(final_result["message"]["content"])
