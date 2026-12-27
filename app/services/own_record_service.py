"""Answers people's questions about their own HR record, like "What is my leave balance?".

The AI writes no SQL here. The code reads one row, using the employee ID from the login, and the AI gets
nothing but that row and the question. So there is no other person's data that a trick could bring out.
"""

import json
import os
from pathlib import Path

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.config.rag_config import RAGConfig
from app.services.hr_db import read_own_record
from app.utils.tracing import trace_sql

_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "own_record_system.md"

NOT_LINKED_ANSWER = (
    "I can't look up your own record, because your login isn't linked to an employee in the HR data. "
    "Please ask HR to add your employee ID to your login."
)


class OwnRecordService:
    def __init__(self, config: RAGConfig | None = None):
        self.config = config or RAGConfig()
        self.llm = ChatOpenAI(
            model=self.config.llm_model,
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=0,
        )
        self.system_prompt = _PROMPT_PATH.read_text(encoding="utf-8")

    def get_response(self, query: str, employee_id: str | None) -> dict:
        events = list(self.stream_response(query, employee_id))
        return {"answer": "".join(text for kind, text in events if kind == "token"), "sources": events[0][1]}

    def stream_response(self, query: str, employee_id: str | None):
        """Yield ("sources", list) once, then ("token", str) chunks."""
        rows = trace_sql(read_own_record, employee_id) if employee_id else []
        if not rows:
            yield ("sources", [])
            yield ("token", NOT_LINKED_ANSWER)
            return

        yield ("sources", ["hr_data.csv"])
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", self.system_prompt),
                ("human", "{user_input}"),
            ]
        )
        chain = prompt | self.llm | StrOutputParser()
        record = json.dumps(rows[0], indent=2, default=str)
        for chunk in chain.stream({"record": record, "user_input": query}, config={"run_name": "Answer"}):
            if chunk:
                yield ("token", chunk)
