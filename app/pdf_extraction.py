
import pymupdf


# 1. Specify the PDF location
pdf_path = "data/resumes/resume.pdf"


# 2. Open the PDF
document = pymupdf.open(pdf_path)


# 3. Print basic PDF information
print("Number of pages:", len(document))


# 4. Extract text from every page
all_text = []

for page_number, page in enumerate(document):

    print(f"\nExtracting page {page_number + 1}...")

    page_text = page.get_text()

    all_text.append(page_text)


# 5. Combine all pages into one string
resume_text = "\n".join(all_text)


# 6. Display extracted text
print("\n========== EXTRACTED RESUME ==========\n")
print(resume_text)


# 7. Close the PDF
document.close()
