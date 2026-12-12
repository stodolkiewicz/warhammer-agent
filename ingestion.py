import asyncio
from typing import List

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

import chunker

load_dotenv()

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small", show_progress_bar=False, chunk_size=50, retry_min_seconds=10
)

vectorstore = PineconeVectorStore(
    index_name="warhammer-rules", embedding=embeddings
)

RULES_FILENAME = "rules.txt"

async def add_batch(batch: List[Document]):
    await vectorstore.aadd_documents(batch)



async def index_documents(file_name: str):
    documents = chunker.load_file_and_chunk_it(file_name)

    batch_size = 10
    batches = [documents[i: i + batch_size] for i in range(0, len(documents), batch_size)]
    tasks = [add_batch(batch) for batch in batches]

    results = await asyncio.gather(*tasks)


async def main():
    print("hi")
    await index_documents(RULES_FILENAME)
    print("done")

if __name__ == "__main__":
    asyncio.run(main())