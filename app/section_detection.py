
import pymupdf
import re

pdf_path = "data/resumes/resume.pdf"

document = pymupdf.open(pdf_path)

resume_text = "\n".join(
    page.get_text()
    for page in document
)

document.close()


# Define known resume section headings

headings = [
    "Career Summary",
    "Adult Care Experience",
    "Childcare Experience",
    "Employment History",
    "Education"
]


# Identify headings and divide the document

sections = {}

current_section = "General Information"

sections[current_section] = []


for line in resume_text.splitlines():

    cleaned_line = line.strip()

    if not cleaned_line:
        continue

    if cleaned_line in headings:

        current_section = cleaned_line

        sections[current_section] = []

    else:

        sections[current_section].append(cleaned_line)


# Display detected sections

for section, content in sections.items():

    print(f"\n========== {section} ==========")

    print("\n".join(content))
