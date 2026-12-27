import os
import re
import time
from typing import Optional, List
from langchain_openai import ChatOpenAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from app.config.rag_config import RAGConfig
from app.services.vector_store import VectorStoreManager

from pathlib import Path
PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "finsolve_system.md"

# Words found in most questions and documents say nothing about the topic.
# "it" is left out because it could mean the IT team; "s" is what remains of "FinSolve's".
COMMON_WORDS = set(
    "a about an and are as at be by can could did do does for from how i in is its of on or our s "
    "that the their there this to was we were what when where which who why with you".split()
)


def split_words(text: str) -> List[str]:
    """Words for keyword search, so "**PostgreSQL**:" matches "PostgreSQL". Decimals like 11.36 stay whole."""
    words = re.findall(r"\w+(?:[.,]\d+)*", text.lower())
    return [word for word in words if word not in COMMON_WORDS]


class RAGService:
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        self.vm = VectorStoreManager()
        self.vectorstore = self.vm.create_or_get_vectorstore()
        self.system_prompt_template = PROMPT_PATH.read_text(encoding="utf-8")
        self.llm = ChatOpenAI(
            model=self.config.llm_model,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            temperature=self.config.temperature,
            model_kwargs={
                "max_completion_tokens": self.config.max_output_tokens,
            },
        )

    def _truncate_chat_history(self, history):
        normalized=[]
        for item in history:
            data = item.model_dump()
            role=data['role']
            content=data['content']
            if role in ("user", "assistant", "human", "ai") and content:
                normalized.append({"role": role, "content": str(content)})

        max_turns = self.config.max_history_turns
        # Newest first, so that a long chat loses its oldest text
        kept, chars_left = [], self.config.max_history_chars
        for turn in reversed(normalized[-max_turns:]):
            if chars_left <= 0:
                break
            content = turn["content"][:chars_left]
            kept.insert(0, {**turn, "content": content})
            chars_left -= len(content)
        return kept

    def standalone_question(self, query, history=None):
        """Turn a follow-up into a full question: "And her manager?" becomes "Who is Isha Chowdhury's manager?".

        With no history, or if the rewrite fails, the question stays as the user typed it.
        """
        history = self._truncate_chat_history(history or [])
        if not history or not self.config.enable_query_rewrite:
            return query
        try:
            return self._rewrite_query(query, history) or query
        except Exception:
            return query

    def _rewrite_query(self, query, history):
        system_message='''
Given the chat history and the latest user message, write the latest message as a full question that makes sense without the history. The full question is used to choose between company documents and the employee table, and then to look up the answer.

Rules:
- Replace words like "she", "that" or "the second one" with the name or topic from the history that they stand for.
- If the message leaves out what it asks for (like "And Finance?"), take that from the history.
- Otherwise keep the user's own words. Do not add anything the user did not ask for.
- If the message already makes sense without the history, return it unchanged, even if the history is about something else.
- If the message is a greeting, thanks or small talk, return it unchanged.
- If the user asks to change, add or delete something, keep it a request. Do not turn it into a question.
- Several employees can have the same name. If the user means one of them, add the employee ID that the history gives for that person. If it is not clear which one, use the name without an ID.
- Do NOT answer the question.
- Return ONLY the full question.
        '''
        messages= [
            SystemMessage(content=system_message)
        ]
        for turn in history:
            if turn['role'] in ("user", "human"):
                messages.append(HumanMessage(content=turn['content']))
            elif turn['role'] in ("assistant", "ai"):
                messages.append(AIMessage(content=turn['content']))
        messages.append(HumanMessage(content=query))
        response = self.llm.invoke(messages, config={"run_name": "Rewrite"})
        standalone = response.content.strip()
        return standalone

    def _format_chat_history(self, history) -> str:
        if not history:
            return "No prior conversation."
        lines = []
        for turn in history:
            role = turn["role"]
            if role in ("user", "human"):
                label = "User"
            elif role in ("assistant", "ai"):
                label = "Assistant"
            else:
                continue
            lines.append(f"{label}: {turn['content']}")
        return "\n".join(lines)

    def get_response(
        self,
        query,
        user_role,
        history=None,
        search_query=None,
    ):
        """Search with search_query, a full question from standalone_question. Without it, one is made here."""
        search_query = search_query or self.standalone_question(query, history)

        if history:
            history = self._truncate_chat_history(history)
        else:
            history=[]

        k = self.config.top_k
        if user_role.lower() == "c-level":
            search_kwargs = {"k": k}
        else:
            search_kwargs = {
                "k": k,
                "filter": {"role": {"$in": [user_role.lower(), "general"]}}
            }

        vector_retriever = self.vectorstore.as_retriever(search_kwargs=search_kwargs)
        allowed_roles = None
        if user_role.lower() != "c-level":
            allowed_roles = [user_role.lower(), "general"]
        bm25_retriever = self._build_bm25_retriever(
            self.vectorstore,
            k,
            allowed_roles,
        )
        if bm25_retriever is None:
            retriever = vector_retriever
        else:
            retriever = EnsembleRetriever(
                retrievers=[vector_retriever, bm25_retriever],
                weights=[
                    1 - self.config.hybrid_weight,
                    self.config.hybrid_weight,
                ],
            )

        style = (self.config.response_style or "default").lower()
        chat_history=self._format_chat_history(history)
        concise_instruction = (
            "Answer concisely in 3-6 sentences unless the user requests more detail. "
        )
    
        text = self.system_prompt_template.replace(
            "{{CONCISE_INSTRUCTION}}",
            concise_instruction if style in {"default", "concise"} else "",
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", text),
            ("human", "{input}"),
        ])

        # 3. Retrieve docs and invoke the chain with timing
        question_answer_chain = create_stuff_documents_chain(self.llm, prompt)

        t0 = time.time()
        docs = retriever.invoke(search_query, config={"run_name": "Search"})
        t1 = time.time()

        result = question_answer_chain.invoke(
            {"input": query, "context": docs, "chat_history": chat_history},
            config={"run_name": "Answer"},
        )
        t2 = time.time()
        answer = result.get("answer") if isinstance(result, dict) else result
        answer_text = str(answer) if answer is not None else ""
        context_chars = sum(len(doc.page_content or "") for doc in docs)

        return {
            "answer": answer,
            "context": docs,
            "timings": {
                "retrieval_ms": round((t1 - t0) * 1000, 2),
                "generation_ms": round((t2 - t1) * 1000, 2),
                "total_ms": round((t2 - t0) * 1000, 2),
            },
            "stats": {
                "context_chars": context_chars,
                "context_docs": len(docs),
                "answer_chars": len(answer_text),
            },
        }

    def stream_response(self, query, user_role, history=None, search_query=None):
        """Yield ("sources", list) once, then ("token", str) chunks."""
        search_query = search_query or self.standalone_question(query, history)

        if history:
            history = self._truncate_chat_history(history)
        else:
            history = []

        k = self.config.top_k
        if user_role.lower() == "c-level":
            search_kwargs = {"k": k}
        else:
            search_kwargs = {
                "k": k,
                "filter": {"role": {"$in": [user_role.lower(), "general"]}},
            }

        vector_retriever = self.vectorstore.as_retriever(search_kwargs=search_kwargs)
        allowed_roles = None
        if user_role.lower() != "c-level":
            allowed_roles = [user_role.lower(), "general"]
        bm25_retriever = self._build_bm25_retriever(
            self.vectorstore,
            k,
            allowed_roles,
        )
        if bm25_retriever is None:
            retriever = vector_retriever
        else:
            retriever = EnsembleRetriever(
                retrievers=[vector_retriever, bm25_retriever],
                weights=[
                    1 - self.config.hybrid_weight,
                    self.config.hybrid_weight,
                ],
            )

        style = (self.config.response_style or "default").lower()
        chat_history = self._format_chat_history(history)
        concise_instruction = (
            "Answer concisely in 3-6 sentences unless the user requests more detail. "
        )
        text = self.system_prompt_template.replace(
            "{{CONCISE_INSTRUCTION}}",
            concise_instruction if style in {"default", "concise"} else "",
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", text),
            ("human", "{input}"),
        ])
        question_answer_chain = create_stuff_documents_chain(self.llm, prompt)
        docs = retriever.invoke(search_query, config={"run_name": "Search"})
        sources = list(
            dict.fromkeys(doc.metadata.get("source") for doc in docs if doc.metadata.get("source"))
        )
        yield ("sources", sources)

        prev = ""
        for chunk in question_answer_chain.stream(
            {"input": query, "context": docs, "chat_history": chat_history},
            config={"run_name": "Answer"},
        ):
            piece = chunk.get("answer") if isinstance(chunk, dict) else chunk
            if not piece:
                continue
            text = str(piece)
            # Some chain streams yield cumulative text; emit deltas only.
            if text.startswith(prev):
                delta = text[len(prev) :]
                prev = text
            else:
                delta = text
                prev += text
            if delta:
                yield ("token", delta)


    def _build_bm25_retriever(self, vectorstore, k: int, allowed_roles: Optional[List[str]] = None):
        try:
            store = vectorstore.get(include=["documents", "metadatas"])
        except Exception:
            return None

        documents = []
        for content, metadata in zip(store.get("documents", []), store.get("metadatas", [])):
            # Apply role-based filtering for BM25 as well, so that
            # non c-level users only see their department + general docs.
            if allowed_roles is not None:
                role = (metadata or {}).get("role")
                if role not in allowed_roles:
                    continue
            documents.append(Document(page_content=content, metadata=metadata))

        if not documents:
            return None

        bm25_retriever = BM25Retriever.from_documents(documents, preprocess_func=split_words)
        bm25_retriever.k = k
        return bm25_retriever
