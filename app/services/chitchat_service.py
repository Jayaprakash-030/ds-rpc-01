"""Lightweight replies for greetings and off-topic redirects."""

import os
from pathlib import Path

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.config.rag_config import RAGConfig

_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "chitchat_system.md"


class ChitchatService:
    def __init__(self, config: RAGConfig | None = None):
        self.config = config or RAGConfig()
        self.llm = ChatOpenAI(
            model=self.config.llm_model,
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=0,
        )
        self.system_prompt = _PROMPT_PATH.read_text(encoding="utf-8")

    def get_response(self, query: str) -> dict:
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", self.system_prompt),
                ("human", "{user_input}"),
            ]
        )
        chain = prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"user_input": query})
        return {"answer": answer, "sources": []}
