"""Save the document passages in Postgres and find them again."""

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_openai import OpenAIEmbeddings
from psycopg.types.json import Jsonb

from app.config.rag_config import RAGConfig
from app.services.database import connect


def _to_documents(rows):
    return [Document(page_content=content, metadata={**metadata, "role": role}) for content, metadata, role in rows]


class PassageStore:
    """In every search, roles are the folders the user may read. None means all of them (c-level)."""

    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        self.embeddings = OpenAIEmbeddings(
            model=self.config.embedding_model,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )
        # start_embedding(question) makes the call in the background and remembers the last 100 questions.
        # It never sees a passage: which ones a user may read is decided in search().
        threads = ThreadPoolExecutor(max_workers=32)
        self.start_embedding = lru_cache(maxsize=100)(
            lambda question: threads.submit(self.embeddings.embed_query, question)
        )

    def _question_embedding(self, question: str) -> List[float]:
        try:
            return self.start_embedding(question).result()
        except Exception:
            self.start_embedding.cache_clear()  # a failed call must not be remembered
            return self.embeddings.embed_query(question)

    def embed(self, chunks: List[Document]):
        """One embedding per passage, made by OpenAI."""
        return self.embeddings.embed_documents([chunk.page_content for chunk in chunks])

    def replace_all(self, conn, chunks: List[Document], embeddings):
        """Swap the old passages for new ones. The app keeps seeing the old ones until conn commits."""
        conn.execute("DELETE FROM passages")
        conn.cursor().executemany(
            "INSERT INTO passages (role, content, metadata, embedding) VALUES (%s, %s, %s, %s::vector)",
            [
                (chunk.metadata["role"], chunk.page_content, Jsonb(chunk.metadata), embedding)
                for chunk, embedding in zip(chunks, embeddings)
            ],
        )

    def all(self, roles: Optional[List[str]]) -> List[Document]:
        with connect() as conn:
            rows = conn.execute(
                """
                SELECT content, metadata, role FROM passages
                WHERE %(roles)s::text[] IS NULL OR role = ANY(%(roles)s)
                ORDER BY id
                """,
                {"roles": roles},
            ).fetchall()
        return _to_documents(rows)

    def search(self, query: str, k: int, roles: Optional[List[str]]) -> List[Document]:
        """The k passages closest in meaning. <-> is pgvector's distance between two embeddings."""
        embedding = self._question_embedding(query)
        with connect() as conn:
            rows = conn.execute(
                """
                SELECT content, metadata, role FROM passages
                WHERE %(roles)s::text[] IS NULL OR role = ANY(%(roles)s)
                ORDER BY embedding <-> %(embedding)s::vector, id
                LIMIT %(k)s
                """,
                {"roles": roles, "embedding": embedding, "k": k},
            ).fetchall()
        return _to_documents(rows)


class PassageRetriever(BaseRetriever):
    """Lets LangChain combine the search by meaning with the search by keyword."""

    store: PassageStore
    k: int
    roles: Optional[List[str]]

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(self, query: str, *, run_manager) -> List[Document]:
        return self.store.search(query, self.k, self.roles)
