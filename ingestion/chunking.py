from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):
    """
    Split documents into smaller chunks for better embeddings.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,      # characters per chunk
        chunk_overlap=50     # overlap to preserve context
    )

    chunks = text_splitter.split_documents(documents)

    return chunks