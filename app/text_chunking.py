import pymupdf

from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1. Extract text from the PDF

pdf_path = "data/resumes/resume.pdf"

document = pymupdf.open(pdf_path)

resume_text = ""

for page in document:
    resume_text += page.get_text() + "\n"

document.close()


# 2. Create the text splitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=80,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)


# 3. Split the document

chunks = text_splitter.split_text(resume_text)


# 4. Display the chunks

print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks):

    print(f"\n========== CHUNK {index + 1} ==========")
    print(chunk)
    print("Characters:", len(chunk))