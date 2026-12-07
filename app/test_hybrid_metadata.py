from hybrid_search import hybrid_search

# Test 1: Search within Projects
results = hybrid_search(
    "Which backend projects have I developed?",
    section="Projects",
    k=3
)

print("\nProject results:")

for result in results:
    print(result["id"], result["section"], result["rrf_score"])


# Test 2: Search within Education
results = hybrid_search(
    "What is my educational qualification?",
    section="Education",
    k=3
)

print("\nEducation results:")

for result in results:
    print(result["id"], result["section"], result["rrf_score"])


# Test 3: Search across all sections
results = hybrid_search(
    "What technologies do I know?",
    section=None,
    k=3
)

print("\nGeneral results:")

for result in results:
    print(result["id"], result["section"], result["rrf_score"])