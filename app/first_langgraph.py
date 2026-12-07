from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


# 1. Define shared state
class CareerState(TypedDict):
    candidate_skills: list[str]
    required_skills: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    roadmap: str


# 2. Define the first node
def analyse_skills(state: CareerState):

    candidate = set(state["candidate_skills"])
    required = set(state["required_skills"])

    return {
        "matched_skills": sorted(candidate & required),
        "missing_skills": sorted(required - candidate)
    }


# 3. Define the second node
def generate_roadmap(state: CareerState):

    missing = state["missing_skills"]

    roadmap = "\n".join(
        f"Learn {skill} and build a practical project."
        for skill in missing
    )

    return {
        "roadmap": roadmap
    }


# 4. Create the graph builder
builder = StateGraph(CareerState)


# 5. Register the nodes
builder.add_node("analyse_skills", analyse_skills)
builder.add_node("generate_roadmap", generate_roadmap)


# 6. Connect the nodes
builder.add_edge(START, "analyse_skills")
builder.add_edge("analyse_skills", "generate_roadmap")
builder.add_edge("generate_roadmap", END)


# 7. Compile the graph
graph = builder.compile()


# 8. Execute the graph
result = graph.invoke({
    "candidate_skills": ["Python", "SQL", "React"],
    "required_skills": ["Python", "SQL", "Docker", "AWS"],
    "matched_skills": [],
    "missing_skills": [],
    "roadmap": ""
})


# 9. Display the results
print("Matched skills:", result["matched_skills"])
print("Missing skills:", result["missing_skills"])
print("\nLearning roadmap:")
print(result["roadmap"])