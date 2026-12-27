import os
from pathlib import Path
from pydantic import BaseModel, Field
from typing import Literal
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from dotenv import load_dotenv

load_dotenv(dotenv_path=".env")

from app.config.rag_config import RAGConfig

APP_DIR_PATH = Path(__file__).resolve().parents[1]
QUERY_ROUTER_PROMPT = APP_DIR_PATH / "prompts" / "query_router.md"

class RouteDecision(BaseModel):
    route: Literal["rag", "hr_sql", "own_record", "chitchat", "change"]
    reasoning: str = Field(description="Give a simple reason on why this route was chosen")

class QueryRouter:
    def __init__(self):
        self.config = RAGConfig()
        self.llm = ChatOpenAI(model = self.config.llm_router_model, api_key=os.getenv("OPENAI_API_KEY"), temperature=0)
        self.query_router_prompt = QUERY_ROUTER_PROMPT.read_text(encoding="utf-8")

    def getroute(self, query):
        router_model = self.llm.with_structured_output(schema=RouteDecision)
        router_prompt = ChatPromptTemplate.from_messages([
            ("system", self.query_router_prompt),
            ("human", "{query}")
        ])
        chain = router_prompt | router_model
        result = chain.invoke({"query":query}, config={"run_name": "Router"})
        return result

if __name__=="__main__":
    query_router = QueryRouter()
    # result = query_router.getroute(query="I want to know who is the manager of the Aadhya Saxena")
    result = query_router.getroute(query="How many leave days does Aadhya Patel have left?")

    print(result)

