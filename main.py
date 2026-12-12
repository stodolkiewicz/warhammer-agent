from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vectorstore = PineconeVectorStore(
    index_name="warhammer-rules", embedding=embeddings
)

system_prompt = (
    "You are a helpful AI assistant that answers questions about Warhammer 40k rules. "
)

@tool
def retrieve_warhammer_rules(query: str, number_of_results: int) -> list[Document]:
    """Retrieve relevant documentation to help answer user queries about Warhammer 40k"""
    retrieved_docs = vectorstore.as_retriever().invoke(query, k=number_of_results)
    return retrieved_docs

model = create_agent(
    model=init_chat_model("gpt-5.5", model_provider="openai"),
    system_prompt=system_prompt,
    tools=[retrieve_warhammer_rules]
)


def main():
    history = []
    # An empty line ends the chat.
    while question := input("you: "):
        history.append(HumanMessage(question))
        result = model.invoke({"messages": history})
        history = result["messages"]
        print(f"llm: {history[-1].text}")


if __name__ == "__main__":
    main()
