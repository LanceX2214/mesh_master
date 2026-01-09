import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    knowledge_dir = os.path.join(base_dir, "knowledge_base")
    persist_dir = os.path.join(base_dir, "vector_db")

    loader = DirectoryLoader(knowledge_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()

    if not documents:
        raise SystemExit("No PDF files found in knowledge_base/")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    embeddings = DashScopeEmbeddings()
    Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=persist_dir,
        collection_name="knowledge_base",
    )

    print(f"Ingested {len(chunks)} chunks into {persist_dir}")


if __name__ == "__main__":
    main()
