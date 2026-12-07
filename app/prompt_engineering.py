
import requests

url = "http://localhost:11434/api/chat"

# System prompt
system_prompt = """
You are CareerOS, an expert technical career advisor.

Your job is to analyse candidates against job requirements.

Rules:
1. Never invent skills or qualifications.
2. Clearly distinguish missing skills from unmentioned skills.
3. Provide practical, prioritised recommendations.
4. Be concise and specific.
"""

# Dynamic candidate information
candidate = {
    "name": "Alex",
    "skills": ["Python", "SQL", "React"],
    "experience": "Built two web applications."
}

job = {
    "role": "Software Engineer",
    "required_skills": ["Python", "SQL", "Docker", "AWS", "Git"]
}

# Prompt template
user_template = """
Analyse this candidate against the job.

Candidate:
Name: {name}
Skills: {skills}
Experience: {experience}

Job:
Role: {role}
Required skills: {required_skills}

Explain:
1. Matching skills.
2. Missing skills.
3. Three priority improvements.
"""

# Fill in the template
user_prompt = user_template.format(
    name=candidate["name"],
    skills=", ".join(candidate["skills"]),
    experience=candidate["experience"],
    role=job["role"],
    required_skills=", ".join(job["required_skills"])
)

# Send to Ollama
payload = {
    "model": "qwen2.5:3b",
    "messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ],
    "stream": False,
    "options": {
        "temperature": 0.2
    }
}

response = requests.post(url, json=payload, timeout=120)
response.raise_for_status()

result = response.json()

print("\nCareerOS Analysis:\n")
print(result["message"]["content"])
