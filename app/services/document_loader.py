from pathlib import Path
import fitz


def load_pdf(file_path: str):

    documents = []

    pdf = fitz.open(file_path)

    for page_number, page in enumerate(pdf):

        text = page.get_text("text")

        if text.strip():

            documents.append({
                "content": text,
                "metadata": {
                    "source": Path(file_path).name,
                    "page": page_number + 1,
                    "file_type": "pdf"
                }
            })

    pdf.close()

    return documents


def load_txt(file_path: str):

    path = Path(file_path)

    content = path.read_text(encoding="utf-8")

    return [{
        "content": content,
        "metadata": {
            "source": path.name,
            "page": None,
            "file_type": "txt"
        }
    }]


def load_document(file_path: str):

    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".txt":
        return load_txt(file_path)

    else:
        raise ValueError(
            f"Unsupported file type: {extension}"
        )