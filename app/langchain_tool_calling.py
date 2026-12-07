
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
import json


# --------------------------------
# 1. Define tools
# --------------------------------

@tool
def compare_skills(
    candidate_skills: list[str],
    required_skills: list[str]
) -> dict:
    """Compare candidate skills with job requirements."""

    candidate = set(candidate_skills)
    required = set(required_skills)

    return {
        "matched_skills": sorted(candidate & required),
        "missing_skills": sorted(required - candidate)
    }


@tool
def generate_roadmap(missing_skills: list[str]) -> str:
    """Generate a basic learning roadmap for missing skills."""

    return "\n".join(
        f"Learn {skill} and build a practical project."
        for skill in missing_skills
    )


# --------------------------------
# 2. Register tools
# --------------------------------

tools = [compare_skills, generate_roadmap]

tools_by_name = {
    tool.name: tool
    for tool in tools
}


# --------------------------------
# 3. Initialise the LLM
# --------------------------------

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

# Make tools available to the model
llm_with_tools = llm.bind_tools(tools)


# --------------------------------
# 4. Create conversation
# --------------------------------

messages = [
    {
        "role": "system",
        "content": """
        You are CareerOS.

        When asked to compare skills, use compare_skills.

        After obtaining missing skills, use generate_roadmap
        to create a learning plan.

        Use tool results when answering the user.
        """
    },
    {
        "role": "human",
        "content": """
        My skills are Python, SQL and React.

        A job requires Python, SQL, Docker and AWS.

        Identify my skill gaps and create a learning roadmap.
        """
    }
]


# --------------------------------
# 5. Ask the LLM to decide
# --------------------------------

ai_message = llm_with_tools.invoke(messages)

print("LLM tool requests:", ai_message.tool_calls)

# Preserve the assistant message
messages.append(ai_message)


# --------------------------------
# 6. Execute requested tools
# --------------------------------

for tool_call in ai_message.tool_calls:

    selected_tool = tools_by_name[tool_call["name"]]

    print("\nExecuting:", selected_tool.name)

    tool_result = selected_tool.invoke(tool_call)

    print("Result:", tool_result)

    messages.append(tool_result)


# --------------------------------
# 7. Ask LLM for final response
# --------------------------------

final_response = llm.invoke(messages)

print("\nCareerOS final answer:\n")
print(final_response.content)
