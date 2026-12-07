
import pymupdf

from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1. Open the PDF

pdf_path = "data/resumes/resume.pdf"

document = pymupdf.open(pdf_path)


# 2. Define the headings

headings = [
    "Career Summary",
    "Adult Care Experience",
    "Childcare Experience",
    "Employment History",
    "Education"
]


# 3. Extract text and preserve page information

sections = {}

current_section = "General Information"

sections[current_section] = []

for page_number, page in enumerate(document):

    page_text = page.get_text()

    for line in page_text.splitlines():

        cleaned_line = line.strip()

        if not cleaned_line:
            continue

        if cleaned_line in headings:

            current_section = cleaned_line

            sections.setdefault(current_section, [])

        else:

            sections[current_section].append({
                "text": cleaned_line,
                "page": page_number + 1
            })

document.close()


# 4. Create a text splitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80
)


# 5. Create final chunks with metadata

final_chunks = []

for section, records in sections.items():

    section_text = "\n".join(
        record["text"] for record in records
    )

    text_chunks = splitter.split_text(section_text)

    for index, chunk in enumerate(text_chunks):

        final_chunks.append({
            "text": chunk,
            "metadata": {
                "source": "resume.pdf",
                "section": section,
                "chunk_id": index,
                "pages": sorted(set(
                    record["page"] for record in records
                ))
            }
        })


# 6. Display final chunks

print("Total chunks:", len(final_chunks))

for chunk in final_chunks:

    print("\n------------------------------")
    print("Section:", chunk["metadata"]["section"])
    print("Pages:", chunk["metadata"]["pages"])
    print("Chunk ID:", chunk["metadata"]["chunk_id"])
    print("Text:", chunk["text"])
