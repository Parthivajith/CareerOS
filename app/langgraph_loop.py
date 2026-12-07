from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


# 1. Define the state
class InterviewState(TypedDict):
    answer: str
    score: int
    attempts: int
    feedback: str


# 2. Evaluate the answer
def evaluate_answer(state: InterviewState):

    score = len(state["answer"].split()) * 2

    return {
        "score": min(score, 10),
        "attempts": state["attempts"] + 1
    }


# 3. Give feedback
def give_feedback(state: InterviewState):

    return {
        "feedback": "Try adding more detail and explaining your reasoning."
    }


# 4. Decide what happens next
def decide_next(state: InterviewState):

    if state["score"] >= 8:
        return END

    if state["attempts"] >= 3:
        return END

    return "give_feedback"


# 5. Build the graph
builder = StateGraph(InterviewState)

builder.add_node("evaluate_answer", evaluate_answer)
builder.add_node("give_feedback", give_feedback)

builder.add_edge(START, "evaluate_answer")

builder.add_conditional_edges(
    "evaluate_answer",
    decide_next
)

builder.add_edge("give_feedback", "evaluate_answer")

graph = builder.compile()


# 6. Run the graph
result = graph.invoke({
    "answer": "A database stores and organizes information.",
    "score": 0,
    "attempts": 0,
    "feedback": ""
})

print("Final score:", result["score"])
print("Attempts:", result["attempts"])
print("Feedback:", result["feedback"])