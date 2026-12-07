from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_core.tools import tool


# TOOL 1: Compare candidate skills with job requirements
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


# TOOL 2: Generate a learning roadmap
@tool
def generate_roadmap(missing_skills: list[str]) -> str:
    """Generate a learning roadmap for missing skills."""

    return "\n".join(
        f"Learn {skill} and build a practical project."
        for skill in missing_skills
    )


# Initialise the LLM
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


# Create the agent
agent = create_agent(
    model=llm,
    tools=[compare_skills, generate_roadmap],
    system_prompt="""
    You are CareerOS, an intelligent AI career assistant.

    When the user asks for a skill gap analysis:
    1. Use compare_skills to identify matched and missing skills.
    2. If skills are missing, use generate_roadmap.
    3. Use the tool results to provide a final answer.
    4. Never invent skills that the candidate has not provided.
    """
)


# Give the agent a task
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": """
            My skills are Python, SQL and React.

            A job requires Python, SQL, Docker and AWS.

            Identify my skill gaps and create a learning roadmap.
            """
        }
    ]
})


# Display the final response
print("\nCareerOS:")
print(result["messages"][-1].content)