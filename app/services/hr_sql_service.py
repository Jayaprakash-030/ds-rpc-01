import os
import json
import logging
from pathlib import Path

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env")

from app.config.rag_config import RAGConfig
from app.services.hr_db import get_schema_description, run_select
from app.utils.tracing import trace_sql

logger = logging.getLogger(__name__)

SQL_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "sql_system.md"
SQL_REPAIR_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "sql_repair.md"
HR_QUERY_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "hr_query_system.md"

_SQL_FAILURE_ANSWER = (
    "I couldn't query the HR data for that question. Please try rephrasing, "
    "or ask about a specific employee, department, or manager."
)
_ANSWER_FAILURE_MESSAGE = (
    "I retrieved HR data but couldn't format the answer. Please try again."
)


def no_access_message(user_role: str) -> str:
    return (
        f"{user_role} role does not have access to this HR data. "
        'You can ask about your own record, for example "What is my leave balance?".'
    )


class HRSQLService:
    def __init__(self):
        self.config = RAGConfig()
        self.llm = ChatOpenAI(
            model=self.config.llm_model,
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=0,
        )
        self.sql_system_prompt = SQL_PROMPT_PATH.read_text(encoding="utf-8")
        self.sql_repair_prompt = SQL_REPAIR_PROMPT_PATH.read_text(encoding="utf-8")
        self.hr_query_system_prompt = HR_QUERY_PROMPT_PATH.read_text(encoding="utf-8")

    def _generate_sql(self, query: str) -> str:
        final_sql_system_prompt = self.sql_system_prompt.replace(
            "{{SCHEMA_DESCRIPTION}}",
            get_schema_description(),
        )
        sql_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", final_sql_system_prompt),
                ("human", "{user_input}"),
            ]
        )
        chain = sql_prompt | self.llm | StrOutputParser()
        return chain.invoke({"user_input": query}, config={"run_name": "Write SQL"}).strip()

    def _repair_sql(self, query: str, bad_sql: str, error: str) -> str:
        """One retry: ask the model to fix SQL using the database/guard error."""
        final_sql_system_prompt = self.sql_system_prompt.replace(
            "{{SCHEMA_DESCRIPTION}}",
            get_schema_description(),
        )
        repair_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", final_sql_system_prompt),
                ("human", self.sql_repair_prompt),
            ]
        )
        chain = repair_prompt | self.llm | StrOutputParser()
        return chain.invoke(
            {
                "user_input": query,
                "bad_sql": bad_sql,
                "error": error,
            },
            config={"run_name": "Fix SQL"},
        ).strip()

    def _run_sql_with_retry(self, query: str):
        sql = self._generate_sql(query)
        try:
            return sql, trace_sql(run_select, sql)
        except Exception as first_err:
            try:
                repaired = self._repair_sql(query, sql, str(first_err))
                return repaired, trace_sql(run_select, repaired)
            except Exception:
                return sql, None

    def _synthesize_chain(self):
        hr_query_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", self.hr_query_system_prompt),
            ]
        )
        return hr_query_prompt | self.llm | StrOutputParser()

    def _synthesize_answer(self, query: str, sql_results) -> str:
        sql_results_json = json.dumps(sql_results, indent=2, default=str)
        return self._synthesize_chain().invoke(
            {
                "SQL_RESULTS": sql_results_json,
                "USER_QUESTION": query,
            },
            config={"run_name": "Answer"},
        )

    def get_sql_response(self, query, user_role):
        if user_role.lower() not in ("c-level", "hr"):
            raise PermissionError(no_access_message(user_role))

        try:
            _sql, sql_results = self._run_sql_with_retry(query)
        except Exception:
            logger.exception("Question failed")
            return {"answer": _SQL_FAILURE_ANSWER, "sources": []}

        if sql_results is None:
            return {"answer": _SQL_FAILURE_ANSWER, "sources": []}

        try:
            answer = self._synthesize_answer(query, sql_results)
        except Exception:
            logger.exception("Question failed")
            return {"answer": _ANSWER_FAILURE_MESSAGE, "sources": ["hr_data.csv"]}

        return {
            "answer": answer,
            "sources": ["hr_data.csv"],
        }

    def stream_sql_response(self, query, user_role):
        """Yield ("sources", list) once, then ("token", str) chunks.

        Raises PermissionError if role is denied.
        """
        if user_role.lower() not in ("c-level", "hr"):
            raise PermissionError(no_access_message(user_role))

        try:
            _sql, sql_results = self._run_sql_with_retry(query)
        except Exception:
            logger.exception("Question failed")
            yield ("sources", [])
            yield ("token", _SQL_FAILURE_ANSWER)
            return

        if sql_results is None:
            yield ("sources", [])
            yield ("token", _SQL_FAILURE_ANSWER)
            return

        yield ("sources", ["hr_data.csv"])
        sql_results_json = json.dumps(sql_results, indent=2, default=str)
        try:
            for chunk in self._synthesize_chain().stream(
                {
                    "SQL_RESULTS": sql_results_json,
                    "USER_QUESTION": query,
                },
                config={"run_name": "Answer"},
            ):
                if chunk:
                    yield ("token", chunk)
        except Exception:
            logger.exception("Question failed")
            yield ("token", _ANSWER_FAILURE_MESSAGE)



if __name__ == "__main__":
    hr_sql_service = HRSQLService()
    llm_response = hr_sql_service.get_sql_response(
        query=(
            "What are the employee ids and name of the employess "
            "who has manager as Aadhya Saxena"
        ),
        user_role="hr",
    )
    print(llm_response)

