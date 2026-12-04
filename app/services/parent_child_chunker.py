from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken

encoding = tiktoken.get_encoding("cl100k_base")

def token_length(text: str) -> int:
    return len(encoding.encode(text))


class ParentChildChunker:

    def __init__(
        self,
        parent_chunk_size=1000,
        child_chunk_size=250,
        child_overlap=50
    ):
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=100,
            length_function=token_length,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_overlap,
            length_function=token_length,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def split(self, text: str):

        parent_chunks = self.parent_splitter.split_text(text)

        results = []

        for parent_index, parent_content in enumerate(parent_chunks):

            child_chunks = self.child_splitter.split_text(
                parent_content
            )

            results.append({
                "parent_index": parent_index,
                "parent_content": parent_content,
                "children": child_chunks
            })

        return results