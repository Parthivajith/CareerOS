
import requests
from pydantic import BaseModel


# 1. Define the expected output structure
class SkillAnalysis(BaseModel):
    matched_skills: list[str]
    missing_skills: list[str]
    recommendation: str


# 2. Define the API endpoint
url = "http://localhost:11434/api/chat"


# 3. Give the LLM a task
prompt = """
Analyse the candidate against the job requirements.

Candidate skills:
Python, SQL, React

Required job skills:
Python, SQL, Docker, AWS

Identify:
- Skills that match
- Required skills that are missing
- A practical learning recommendation
"""


# 4. Prepare the API request
payload = {
    "model": "qwen2.5:3b",
    "messages": [
        {
            "role": "user",
            "content": prompt
        }
    ],
    "format": SkillAnalysis.model_json_schema(),
    "stream": False
}


# 5. Send request to Ollama
response = requests.post(url, json=payload, timeout=120)
response.raise_for_status()

result = response.json()


# 6. Validate the LLM response using Pydantic
analysis = SkillAnalysis.model_validate_json(
    result["message"]["content"]
)


# 7. Display the validated result
print("\nSKILL ANALYSIS")
print("Matched:", analysis.matched_skills)
print("Missing:", analysis.missing_skills)
print("Recommendation:", analysis.recommendation)
