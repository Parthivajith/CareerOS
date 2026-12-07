
from pydantic import BaseModel, Field


# Individual education record
class Education(BaseModel):

    degree: str

    institution: str

    graduation_year: str


# Individual project record
class Project(BaseModel):

    name: str

    description: str

    technologies: list[str]


# Individual experience record
class Experience(BaseModel):

    role: str

    organization: str

    description: str

    technologies: list[str]


# Complete candidate profile
class CandidateProfile(BaseModel):

    name: str

    email: str

    education: list[Education]

    technical_skills: list[str]

    projects: list[Project]

    experience: list[Experience]


# Test the schema
if __name__ == "__main__":

    profile = CandidateProfile(

        name="Sample Candidate",

        email="candidate@example.com",

        education=[
            Education(
                degree="B.Tech CSE",
                institution="Sample University",
                graduation_year="2026"
            )
        ],

        technical_skills=[
            "Python",
            "React",
            "Django",
            "MySQL"
        ],

        projects=[
            Project(
                name="Hospital Management System",
                description="Hospital management application",
                technologies=[
                    "React",
                    "Django",
                    "MySQL"
                ]
            )
        ],

        experience=[]
    )

    print(profile.model_dump_json(indent=4))
