from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def split_pdfs(
    folder: str = "sample.pdf",
    chunk_size: int = 2000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Read all PDFs in a folder and split them into overlapping chunks."""
    docs = []
    for pdf_path in sorted(Path(folder).glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": pdf_path.name, "page": page_num},
                    )
                )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)


if __name__ == "__main__":
    chunks = split_pdfs()
    print(f"Total chunks: {len(chunks)}")
    print(chunks[0].metadata)
    print(chunks[0].page_content[:300])
