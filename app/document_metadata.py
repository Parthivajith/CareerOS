
import pymupdf

pdf_path = "data/resumes/resume.pdf"

document = pymupdf.open(pdf_path)

pages = []

for page_number, page in enumerate(document):

    page_text = page.get_text()

    page_record = {
        "text": page_text,
        "metadata": {
            "source": "resume.pdf",
            "page": page_number + 1
        }
    }

    pages.append(page_record)

document.close()


# Inspect extracted page records

for page_record in pages:

    print("\nPage:", page_record["metadata"]["page"])
    print("Source:", page_record["metadata"]["source"])
    print("Text:", page_record["text"][:200])
