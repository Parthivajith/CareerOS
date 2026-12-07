
import requests
import json


# ----------------------------------
# 1. Define Python tools
# ----------------------------------

def compare_skills(candidate_skills, required_skills):

    matched = set(candidate_skills) & set(required_skills)
    missing = set(required_skills) - set(candidate_skills)

    return {
        "matched_skills": sorted(matched),
        "missing_skills": sorted(missing)
    }


def generate_roadmap(missing_skills):

    roadmap = []

    for skill in missing_skills:
        roadmap.append({
            "skill": skill,
            "action": f"Study {skill} fundamentals and build a practical project."
        })

    return {"roadmap": roadmap}


# ----------------------------------
# 2. Create a tool registry
# ----------------------------------

tool_registry = {
    "compare_skills": compare_skills,
    "generate_roadmap": generate_roadmap
}


# ----------------------------------
# 3. Describe tools to the LLM
# ----------------------------------

tools = [
    {
        "type": "function",
        "function": {
            "name": "compare_skills",
            "description": "Compare candidate skills with job requirements.",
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
    },
    {
        "type": "function",
        "function": {
            "name": "generate_roadmap",
            "description": "Generate a basic learning roadmap for missing skills.",
            "parameters": {
                "type": "object",
                "properties": {
                    "missing_skills": {
                        "type": "array",
                        "items": {"type": "string"}
                    }
                },
                "required": ["missing_skills"]
            }
        }
    }
]


# ----------------------------------
# 4. Initialise conversation
# ----------------------------------

messages = [
    {
        "role": "system",
        "content": """
        You are CareerOS, an AI career assistant.

        You can use tools to:
        1. Compare candidate skills.
        2. Generate learning roadmaps.

        First compare skills when required.
        Then generate a roadmap using the missing skills.

        Use tool results when answering.
        """
    },
    {
        "role": "user",
        "content": """
        My skills are Python, SQL and React.

        A job requires Python, SQL, Docker and AWS.

        Identify my skill gaps and create a roadmap.
        """
    }
]


# ----------------------------------
# 5. Agent loop
# ----------------------------------

url = "http://localhost:11434/api/chat"

MAX_ITERATIONS = 5

for iteration in range(MAX_ITERATIONS):

    print(f"\n--- Agent iteration {iteration + 1} ---")

    payload = {
        "model": "qwen2.5:3b",
        "messages": messages,
        "tools": tools,
        "stream": False
    }

    response = requests.post(url, json=payload, timeout=120)
    response.raise_for_status()

    assistant_message = response.json()["message"]

    # Preserve the assistant's message
    messages.append(assistant_message)

    tool_calls = assistant_message.get("tool_calls", [])

    # No more tools requested: final response
    if not tool_calls:

        print("\nCareerOS final answer:\n")
        print(assistant_message["content"])
        break

    # Execute every requested tool
    for tool_call in tool_calls:

        function_name = tool_call["function"]["name"]
        arguments = tool_call["function"]["arguments"]

        print("Tool requested:", function_name)

        # Only execute registered tools
        if function_name not in tool_registry:
            raise ValueError("Unknown tool requested")

        function = tool_registry[function_name]

        tool_result = function(**arguments)

        print("Tool result:", tool_result)

        # Return the result to the LLM
        messages.append({
            "role": "tool",
            "tool_name": function_name,
            "content": json.dumps(tool_result)
        })

else:
    print("\nAgent stopped: maximum iterations reached.")
