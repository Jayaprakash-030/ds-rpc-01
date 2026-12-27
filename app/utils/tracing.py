"""Save each chat question to Langfuse as one trace: a record of its steps.

Nothing is saved, and the app runs as if this file weren't here, unless the server
was started with LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env. The evals call
the app without starting the server, so they are never traced.
"""

import logging
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from threading import Thread

from langchain_core.tracers.context import register_configure_hook
from langfuse import Langfuse, propagate_attributes
from langfuse.langchain import CallbackHandler

from app.utils.prompts import prompt_versions

logger = logging.getLogger(__name__)

# The two searches inside a document search, in plain words
STEP_NAMES = {
    "PassageRetriever": "Search by meaning",
    "BM25Retriever": "Search by keyword",
}
SEND_SECONDS = 3
SECRET_KEY = re.compile(r"\b[sp]k-[\w*.-]{6,}")

# The app reads its prompts once, when it starts, so these are read then too
PROMPT_VERSIONS = {f"prompt_{name}": version for name, version in prompt_versions().items()}

_langfuse = None  # set by start_tracing

# The recorder of the question being answered. LangChain looks here on every AI call and search.
_recorder = ContextVar("trace_recorder", default=None)
register_configure_hook(_recorder, inheritable=True)


def start_tracing(*llms):
    """Turn tracing on if the keys are set. llms are the models that stream answers."""
    global _langfuse
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return
    try:
        _langfuse = Langfuse()
        for llm in llms:
            llm.client = _StreamTokenCounter(llm.client)
        print("Tracing is on: each question is saved to Langfuse")
    except Exception:
        _langfuse = None
        logger.exception("Tracing couldn't start, so questions won't be saved")


def stop_tracing():
    """Send what is still waiting."""
    if _langfuse:
        _langfuse.shutdown()


def _send_before_pause():
    """AWS Lambda pauses the app as soon as an answer is out, so there everything is sent first.

    Anywhere else the app keeps running, and Langfuse sends in the background.
    """
    if os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        # Langfuse waits for as long as it takes, so this gives up when Langfuse is slow or down
        sending = Thread(target=_langfuse.flush, daemon=True)
        sending.start()
        sending.join(SEND_SECONDS)


class ChatTrace:
    """One question. Every step that runs through run() or stream() is saved under it."""

    def __init__(self, question, role):
        self.root = None
        self.trace_id = None  # stays None when the question isn't traced
        self.answer = ""
        # A streamed answer is made in many short turns, each on any free thread.
        # Running them all in this context is what keeps them in the same trace.
        self.context = copy_context()
        if _langfuse:
            try:
                self.context = self.context.run(self._start, question, role)
            except Exception:
                logger.exception("This question couldn't be traced")

    def _start(self, question, role):
        name = "Chat question"
        with (
            propagate_attributes(trace_name=name, tags=[f"role: {role}"], metadata=PROMPT_VERSIONS),
            _langfuse.start_as_current_observation(name=name, input=question, end_on_exit=False) as root,
        ):
            _recorder.set(_StepRecorder())
            self.root = root
            self.trace_id = root.trace_id
            # The copy still has this question open after the "with" ends here
            return copy_context()

    def run(self, func, *args, **kwargs):
        try:
            return self.context.run(func, *args, **kwargs)
        except Exception as exc:
            self.finish(error=exc)
            raise

    def stream(self, events):
        """Pass on ("sources", list) and ("token", str) events, and finish the trace after the last one."""
        try:
            while (event := self.run(next, events, None)) is not None:
                if event[0] == "token":
                    self.answer += event[1]
                yield event
        finally:
            # Also runs when the user closes the page halfway
            self.context.run(events.close)
            self.finish(self.answer)

    def finish(self, answer="", error=None):
        if self.root is None:
            return
        self.root.update(output=answer or self.answer or None)
        if error is not None:
            self.root.update(level="ERROR", status_message=_without_keys(error))
        self.root.end()
        self.root = None
        _send_before_pause()


def save_feedback(trace_id, answered_at, helpful, comment):
    """Save a thumbs up or down on a question's trace. Returns False if tracing is off.

    It is sent in the background, so a slow or broken Langfuse never holds up the user.
    """
    if _langfuse is None:
        return False
    _langfuse.create_score(
        name="user-feedback",
        value=1 if helpful else 0,
        data_type="BOOLEAN",
        comment=comment,
        trace_id=trace_id,
        # Langfuse replaces a score that has the same name, id and time, so a changed
        # rating takes the place of the first one. That's why the time is the answer's.
        score_id=f"user-feedback-{trace_id}",
        timestamp=answered_at,
    )
    _send_before_pause()
    return True


def trace_sql(run_sql, sql):
    """Run the SQL and save it with its rows. LangChain only reports AI calls and searches."""
    if _recorder.get() is None:
        return run_sql(sql)
    with _langfuse.start_as_current_observation(name="Run SQL", input=sql) as step:
        try:
            rows = run_sql(sql)
        except Exception as exc:
            step.update(level="ERROR", status_message=str(exc))
            raise
        step.update(output={"row_count": len(rows), "rows": rows})
        return rows


def _without_keys(error):
    """OpenAI's message about a wrong API key repeats part of the key."""
    return SECRET_KEY.sub("[key]", str(error) or type(error).__name__)


class _StepRecorder(CallbackHandler):
    """Save AI calls and searches, each under the run_name given where it is called.

    LangChain also reports every small part of a chain, like filling in the prompt.
    Those are skipped, so a trace reads as a short list of steps.
    """

    def __init__(self):
        super().__init__()
        self.chain_names = {}
        self.stream_usage = None

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, name=None, **kwargs):
        self.chain_names[run_id] = self.chain_names.get(parent_run_id) or name

    def on_chain_end(self, outputs, **kwargs):
        pass

    def on_chain_error(self, error, **kwargs):
        pass

    def on_chat_model_start(self, serialized, messages, *, parent_run_id=None, name=None, **kwargs):
        name = self.chain_names.get(parent_run_id) or name
        self.stream_usage = None
        super().on_chat_model_start(
            serialized, messages, parent_run_id=parent_run_id, name=name, **kwargs
        )

    def on_llm_end(self, response, **kwargs):
        if self.stream_usage:
            response = response.copy(update={"llm_output": {"token_usage": self.stream_usage}})
        super().on_llm_end(response, **kwargs)

    def on_llm_error(self, error, **kwargs):
        super().on_llm_error(Exception(_without_keys(error)), **kwargs)

    def on_retriever_error(self, error, **kwargs):
        super().on_retriever_error(Exception(_without_keys(error)), **kwargs)

    def get_langchain_run_name(self, serialized, **kwargs):
        name = super().get_langchain_run_name(serialized, **kwargs)
        return STEP_NAMES.get(name, name)


class _StreamTokenCounter:
    """Ask OpenAI for the token counts of a streamed answer. LangChain 0.1 throws them away."""

    def __init__(self, client):
        self.client = client

    def create(self, **params):
        if _recorder.get() is None or not params.get("stream"):
            return self.client.create(**params)
        return self._stream(params)

    @contextmanager
    def _stream(self, params):
        with self.client.create(**{**params, "stream_options": {"include_usage": True}}) as chunks:
            yield self._note_usage(chunks)

    def _note_usage(self, chunks):
        for chunk in chunks:
            if chunk.usage:
                _recorder.get().stream_usage = chunk.usage.model_dump()
            yield chunk
