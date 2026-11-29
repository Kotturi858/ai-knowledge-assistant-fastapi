from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken


class TextChunker:

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100
    ):

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def split_documents(self, documents):

        chunks = []

        for document in documents:

            split_texts = self.splitter.split_text(
                document["content"]
            )

            for index, text in enumerate(split_texts):

                chunks.append({
                    "content": text,
                    "metadata": {
                        **document["metadata"],
                        "chunk_index": index,
                        "chunk_size": len(
                            tiktoken.get_encoding(
                                "cl100k_base"
                            ).encode(text)
                        )
                    }
                })

        return chunks