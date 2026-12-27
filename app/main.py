import json
import logging
import os
import secrets
from contextlib import asynccontextmanager
from typing import List
from pathlib import Path
from pydantic import BaseModel, Field
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials, HTTPAuthorizationCredentials, HTTPBearer
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=env_path)

from app.utils.query_router import QueryRouter
from app.utils.tracing import ChatTrace, save_feedback, start_tracing, stop_tracing
from app.services.hr_sql_service import HRSQLService, no_access_message
from app.services.own_record_service import OwnRecordService
from app.services.chitchat_service import ChitchatService
from app.auth import (
    authenticate_user,
    create_access_token,
    create_feedback_token,
    decode_access_token,
    read_feedback_token,
)
from app.config.rag_config import RAGConfig
from app.services.database import count_question, count_rows
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"

# How many questions all users together may ask in a day. Empty means no limit, and 0 pauses the chat.
DAILY_QUESTION_LIMIT = int(os.getenv("DAILY_QUESTION_LIMIT") or -1)

# The buttons on the login page that let a visitor try each role without a password.
# The visitor becomes this employee of the sample data, so "my leave balance" has an answer. Nobody there is c-level.
DEMO_LOGIN = os.getenv("DEMO_LOGIN", "").lower() == "true"
DEMO_EMPLOYEES = {
    "engineering": ("FINEMP1024", "Reyansh Mehta"),
    "finance": ("FINEMP1079", "Krishna Iyer"),
    "marketing": ("FINEMP1007", "Prisha Mehta"),
    "hr": ("FINEMP1055", "Aditya Saxena"),
    "c-level": (None, "Demo visitor"),
}

def rate_limit_key(request:Request):
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        try:
            user = decode_access_token(auth.removeprefix("Bearer ").strip())
            if user and user.get("username"):
                return f"user:{user['username']}"
        except Exception:
            pass
    return f"ip:{get_remote_address(request)}"

limiter=Limiter(key_func=rate_limit_key) # get_remote_address can be the default

@asynccontextmanager
async def lifespan(app: FastAPI):
    start_tracing(rag_service.llm, hr_sql_service.llm, own_record_service.llm, chitchat_service.llm)
    yield
    stop_tracing()

app = FastAPI(lifespan=lifespan)
app.state.limiter=limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Browser CORS for the Next.js app (web/). Comma-separated origins via CORS_ORIGINS.
cors_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv("CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)
security = HTTPBasic(auto_error=False)
bearer_security = HTTPBearer(auto_error=False)
rag_config = RAGConfig()
rag_service = RAGService(config=rag_config)
query_router = QueryRouter()
hr_sql_service = HRSQLService()
own_record_service = OwnRecordService(config=rag_config)
chitchat_service = ChitchatService(config=rag_config)

# Authentication dependency
def authenticate(credentials: HTTPBasicCredentials | None = Depends(security)):
    if credentials is None:
        raise HTTPException(401, detail="Invalid credentials")
    try:
        user = authenticate_user(credentials.username, credentials.password)
    except ValueError:
        raise HTTPException(status_code=500, detail="Authentication is not configured")
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return {"username": user.username, "role": user.role, "employee_id": user.employee_id}

def authenticate_token(credentials: HTTPAuthorizationCredentials | None = Depends(bearer_security)):
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Bearer token required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        user = decode_access_token(credentials.credentials)
    except ValueError:
        raise HTTPException(
            status_code=500,
            detail="Authentication is not configured",
        )

    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user

# Login endpoint
@app.post("/login")
@limiter.limit("5/minute")
def login(request:Request, user=Depends(authenticate)):
    access_token = create_access_token(user['username'], user['role'], user['employee_id'])
    return {
        "access_token": access_token,
        "token_type": "bearer"
    }

class DemoLoginRequest(BaseModel):
    role: str


@app.get("/demo")
def demo():
    """The roles that can be tried without a password. The web app shows a button for each."""
    return {"roles": list(DEMO_EMPLOYEES) if DEMO_LOGIN else []}


@app.post("/demo/login")
@limiter.limit("10/minute")
def demo_login(request: Request, demo_user: DemoLoginRequest):
    if not DEMO_LOGIN or demo_user.role not in DEMO_EMPLOYEES:
        raise HTTPException(status_code=403, detail="This role can't be tried without a password.")
    # Every visitor gets a name of their own, so nobody can rate someone else's answers
    username = f"demo-{secrets.token_hex(8)}"
    employee_id, name = DEMO_EMPLOYEES[demo_user.role]
    return {
        "access_token": create_access_token(username, demo_user.role, employee_id),
        "token_type": "bearer",
        "role": demo_user.role,
        "name": name,
    }


@app.get("/health")
def health():
    return {"status":"ok"}

@app.get("/ready")
def ready():
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=503, detail="OPENAI API KEY is not set")

    try:
        passages, employees = count_rows()
    except Exception:
        logger.exception("The database isn't ready")
        raise HTTPException(status_code=503, detail="The database can't be reached, or it has no tables yet")
    if not passages or not employees:
        raise HTTPException(status_code=503, detail="The database is empty")
    return {"status": "ready", "chunk_count": passages, "employee_count": employees}

# Protected test endpoint
@app.get("/test")
def test(user=Depends(authenticate_token)):
    return {"message": f"Hello {user['username']}! You can now chat.", "role": user["role"]}


class OneChatHistory(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    history: List[OneChatHistory] = []


# The answer to "Change Sara's salary". It is fixed, so no AI can claim that something was changed.
CHANGE_REPLY = (
    "I can't change records or submit requests, so nothing was changed. "
    "For employee records, leave and expense claims, please use the HRMS portal. "
    "If you also have a question, send it on its own and I'll answer it."
)


def stream_change_reply():
    yield ("sources", [])
    yield ("token", CHANGE_REPLY)


def check_message(text: str):
    """Refuse a message that is empty or too long before any AI call, so it costs nothing."""
    if not text.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")
    limit = rag_config.max_message_chars
    if len(text) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"Your message has {len(text):,} characters. The limit is {limit:,}.",
        )


def choose_route(message: ChatRequest) -> tuple[str, str]:
    # A follow-up like "And her manager?" becomes a full question before anything reads it
    question = rag_service.standalone_question(message.message, message.history)
    # A document search needs the question's embedding, so OpenAI makes it while the router is choosing.
    # The other routes don't use it, which wastes a call that costs almost nothing.
    rag_service.passages.start_embedding(question)
    return question, query_router.getroute(query=question)["route"]


def check_daily_limit():
    """Count the question, or refuse it before any AI call once today's limit is reached."""
    if DAILY_QUESTION_LIMIT < 0:
        return
    try:
        counted = count_question(DAILY_QUESTION_LIMIT)
    except Exception:
        logger.exception("Question failed")
        raise HTTPException(status_code=503, detail="Chat service temporarily unavailable. Please try again.")
    if not counted:
        raise HTTPException(
            status_code=429,
            detail="All questions for today have been used. The chat opens again at midnight UTC.",
        )


# Protected production chat endpoint
@app.post("/chat")
@limiter.limit("20/minute")
def query(
    request:Request,
    message: ChatRequest,
    user=Depends(authenticate_token),
):

    check_message(message.message)

    check_daily_limit()
    trace = ChatTrace(message.message, user["role"])
    response = trace.run(answer_question, message, user)
    trace.finish(response["answer"])
    return {**response, **feedback_field(trace, user)}


def feedback_field(trace: ChatTrace, user: dict) -> dict:
    # Without tracing there is nowhere to save a rating, so the web app gets no token and shows no buttons
    if trace.trace_id is None:
        return {}
    return {"feedback_token": create_feedback_token(user["username"], trace.trace_id)}


def answer_question(message: ChatRequest, user: dict) -> dict:
    question, route = choose_route(message)
    if route == "rag":
        try:
            result = rag_service.get_response(
                message.message,
                user_role=user["role"],
                history=message.history,
                search_query=question,
            )
        except HTTPException:
            raise
        except Exception:
            logger.exception("Question failed")
            raise HTTPException(status_code=503,
                detail="Chat service temporarily unavailable. Please try again.")

        # Response for frontend: answer + sources (and role for display)
        return {
            "answer": result["answer"],
            "sources": list(dict.fromkeys(doc.metadata.get("source") for doc in result["context"])),
            "role": user["role"]
            }
    elif route == "hr_sql":
        try:
            result = hr_sql_service.get_sql_response(
                query=question,
                user_role=user["role"],
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except HTTPException:
            raise
        except Exception:
            logger.exception("Question failed")
            raise HTTPException(status_code=503,
            detail="Chat service is temporarily unavailable. Please try again")
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "role": user["role"]
        }
    elif route == "own_record":
        try:
            result = own_record_service.get_response(question, user["employee_id"])
        except Exception:
            logger.exception("Question failed")
            raise HTTPException(
                status_code=503,
                detail="Chat service temporarily unavailable. Please try again.",
            )
        return {**result, "role": user["role"]}
    elif route == "change":
        return {"answer": CHANGE_REPLY, "sources": [], "role": user["role"]}
    else:
        # chitchat + any unexpected route: no retrieval, empty sources
        try:
            result = chitchat_service.get_response(question)
        except Exception:
            logger.exception("Question failed")
            raise HTTPException(
                status_code=503,
                detail="Chat service temporarily unavailable. Please try again.",
            )
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "role": user["role"],
        }


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/chat/stream")
@limiter.limit("20/minute")
def query_stream(
    request: Request,
    message: ChatRequest,
    user=Depends(authenticate_token),
):
    check_message(message.message)

    check_daily_limit()
    trace = ChatTrace(message.message, user["role"])
    try:
        question, route = trace.run(choose_route, message)
    except Exception:
        logger.exception("Question failed")
        raise HTTPException(
            status_code=503,
            detail="Chat service temporarily unavailable. Please try again.",
        )

    # Fail closed before opening the stream when possible
    if route == "hr_sql" and user["role"].lower() not in ("c-level", "hr"):
        denied = no_access_message(user["role"])
        trace.finish(error=denied)
        raise HTTPException(status_code=403, detail=denied)

    def event_generator():
        try:
            if route == "rag":
                events = rag_service.stream_response(
                    message.message,
                    user_role=user["role"],
                    history=message.history,
                    search_query=question,
                )
            elif route == "hr_sql":
                events = hr_sql_service.stream_sql_response(
                    query=question,
                    user_role=user["role"],
                )
            elif route == "own_record":
                events = own_record_service.stream_response(question, user["employee_id"])
            elif route == "change":
                events = stream_change_reply()
            else:
                events = chitchat_service.stream_response(question)

            for kind, payload in trace.stream(events):
                if kind == "sources":
                    yield _sse("sources", {"sources": payload})
                elif kind == "token":
                    yield _sse("token", {"content": payload})
            yield _sse("done", {"role": user["role"], **feedback_field(trace, user)})
        except PermissionError as exc:
            yield _sse("error", {"detail": str(exc)})
        except Exception:
            # The answer has already started, so only the log can tell that it broke off
            logger.exception("Question failed")
            yield _sse(
                "error",
                {"detail": "Chat service temporarily unavailable. Please try again."},
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


class FeedbackRequest(BaseModel):
    feedback_token: str
    helpful: bool
    comment: str = Field("", max_length=1000)


@app.post("/feedback")
@limiter.limit("60/minute")
def feedback(request: Request, rating: FeedbackRequest, user=Depends(authenticate_token)):
    answer = read_feedback_token(rating.feedback_token, user["username"])
    if answer is None:
        raise HTTPException(status_code=403, detail="You can only rate answers to your own questions.")
    if not save_feedback(**answer, helpful=rating.helpful, comment=rating.comment.strip()):
        raise HTTPException(status_code=503, detail="Ratings are turned off.")
    return {"status": "ok"}
