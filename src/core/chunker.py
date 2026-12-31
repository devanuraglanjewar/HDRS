from langchain_text_splitters import RecursiveCharacterTextSplitter

class SemanticChunker:
    """Splits text into chunks using LangChain's RecursiveCharacterTextSplitter."""

    def __init__(self, chunk_size=1500, chunk_overlap=300):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""]
        )

    def chunk_text(self, text: str, source_name: str, page_number: int = None) -> list:
        meta = {"source": source_name}
        if page_number is not None:
            meta["page_number"] = int(page_number)
        langchain_docs = self.splitter.create_documents(
            texts=[text],
            metadatas=[meta]
        )
        
        chunks = []
        for i, doc in enumerate(langchain_docs):
            chunk_meta = {
                "source": doc.metadata.get("source"),
                "chunk_index": i
            }
            if page_number is not None:
                chunk_meta["page_number"] = int(page_number)
            chunks.append({
                "text": doc.page_content,
                "metadata": chunk_meta
            })
        return chunks

    def chunk_pages(self, pages: list, source_name: str) -> list:
        """Chunk a list of (page_number, page_text) tuples while preserving 1-based page numbers."""
        all_chunks = []
        global_idx = 0
        for page_num, page_text in pages:
            if not page_text or not page_text.strip():
                continue
            page_chunks = self.splitter.create_documents(
                texts=[page_text],
                metadatas=[{"source": source_name, "page_number": int(page_num)}]
            )
            for doc in page_chunks:
                all_chunks.append({
                    "text": doc.page_content,
                    "metadata": {
                        "source": doc.metadata.get("source"),
                        "chunk_index": global_idx,
                        "page_number": int(page_num),
                    }
                })
                global_idx += 1
        return all_chunks
