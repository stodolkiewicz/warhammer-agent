from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

RULES_FILENAME = "rules.txt"
text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=400)

def load_file_and_chunk_it(file_name: str) -> List[Document]:
    rules = Path(file_name).read_text(encoding="utf-8")
    text_chunks = text_splitter.split_text(text=rules)
    docs = [
        Document(
            page_content=text_chunk,
            metadata={
                "source_file": file_name,
                "chunk_number": chunk_number,
                "total_number_of_chunks": len(text_chunks)
            },
        )
        for chunk_number, text_chunk in enumerate(
            text_chunks
        )
    ]
    return docs

def main():
    docs = load_file_and_chunk_it(RULES_FILENAME)

    for doc in docs:
        number = doc.metadata["chunk_number"] + 1
        total = doc.metadata["total_number_of_chunks"]
        print(
            f"\n{'=' * 30} chunk {number}/{total} {'=' * 30}\n",
            doc.page_content,
            sep="\n",
        )


if __name__ == "__main__":
    main()