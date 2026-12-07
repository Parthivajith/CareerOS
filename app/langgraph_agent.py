
from typing import Literal

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition


# 1. Define our tools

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
    """Generate a learning roadmap for missing skills."""

    return "\n".join(
        f"Learn {skill} and build a practical project."
        for skill in missing_skills
    )


tools = [compare_skills, generate_roadmap]


# 2. Initialise the LLM and bind tools

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

llm_with_tools = llm.bind_tools(tools)


# 3. Define the LLM node

def call_model(state: MessagesState):

    system_message = SystemMessage(
        content="""
        You are CareerOS, an intelligent career assistant.

        When asked for skill gap analysis:
        1. Use compare_skills first.
        2. If skills are missing, use generate_roadmap.
        3. Use tool results in your final answer.
        4. Never invent candidate skills.
        """
    )

    response = llm_with_tools.invoke(
        [system_message] + state["messages"]
    )

    return {"messages": [response]}


# 4. Create the graph builder

builder = StateGraph(MessagesState)


# 5. Register the nodes

builder.add_node("llm", call_model)
builder.add_node("tools", ToolNode(tools))


# 6. Connect the nodes

builder.add_edge(START, "llm")

builder.add_conditional_edges(
    "llm",
    tools_condition
)

builder.add_edge("tools", "llm")


# 7. Compile the graph

graph = builder.compile()


# 8. Execute the agent

result = graph.invoke(
    {
        "messages": [
            HumanMessage(
                content="""
                My skills are Python, SQL and React.

                A job requires Python, SQL, Docker and AWS.

                Identify my skill gaps and create a learning roadmap.
                """
            )
        ]
    },
    config={"recursion_limit": 10}
)


# 9. Print the final response

print("\nCareerOS:\n")
print(result["messages"][-1].content)
