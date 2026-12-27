"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import { ApiError, errorMessage, sendChatStream } from "@/lib/api";
import { roleInfo } from "@/lib/roles";
import type { AuthSession, ChatHistoryMessage, UiMessage } from "@/lib/types";
import { FeedbackButtons } from "./FeedbackButtons";

interface ChatViewProps {
  session: AuthSession;
  onLogout: () => void;
  onSessionExpired: () => void;
}

function newId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

export function ChatView({
  session,
  onLogout,
  onSessionExpired,
}: ChatViewProps) {
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const { label, questions } = roleInfo(session.role);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort("cancel");
    };
  }, []);

  function clearChat() {
    abortRef.current?.abort("cancel");
    abortRef.current = null;
    setMessages([]);
    setError(null);
    setInfo(null);
    setLoading(false);
  }

  function cancelRequest() {
    if (!abortRef.current) return;
    abortRef.current.abort("cancel");
    abortRef.current = null;
    setLoading(false);
    setInfo("Request canceled. The server may still finish in the background.");
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    void ask(input.trim());
  }

  async function ask(prompt: string) {
    if (!prompt || loading) return;

    setError(null);
    setInfo(null);

    const priorHistory: ChatHistoryMessage[] = messages.map((m) => ({
      role: m.role,
      content: m.content,
    }));

    const userMessage: UiMessage = {
      id: newId(),
      role: "user",
      content: prompt,
    };
    const assistantId = newId();

    setMessages((prev) => [
      ...prev,
      userMessage,
      { id: assistantId, role: "assistant", content: "", sources: [] },
    ]);
    setInput("");
    setLoading(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await sendChatStream(
        session.accessToken,
        { message: prompt, history: priorHistory },
        {
          onToken: (content) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, content: m.content + content }
                  : m,
              ),
            );
          },
          onSources: (sources) => {
            const uniqueSources = Array.from(new Set(sources));
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, sources: uniqueSources } : m,
              ),
            );
          },
          onDone: (_role, feedbackToken) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, feedbackToken } : m,
              ),
            );
          },
        },
        controller.signal,
      );
    } catch (err) {
      if (err instanceof ApiError && err.kind === "abort") {
        return;
      }
      if (err instanceof ApiError && err.kind === "auth") {
        setError(errorMessage(err));
        onSessionExpired();
        return;
      }
      setError(errorMessage(err));
      if (err instanceof ApiError && err.status === 413) {
        // Too long: put the text back so it can be shortened, and keep it out of the history
        setInput(prompt);
        setMessages((prev) =>
          prev.filter((m) => m.id !== userMessage.id && m.id !== assistantId),
        );
        return;
      }
      // Drop empty assistant bubble on hard failure
      setMessages((prev) =>
        prev.filter((m) => !(m.id === assistantId && !m.content)),
      );
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      setLoading(false);
    }
  }

  return (
    <div className="chat-shell">
      <aside className="chat-sidebar">
        <div className="sidebar-brand">
          <p className="brand-mark">FinSolve</p>
          <h1>Secure Chat</h1>
        </div>

        <div className="session-card">
          <p className="session-label">Signed in</p>
          <p className="session-user">{session.username}</p>
          <p className="session-role">
            Role <span>{label}</span>
          </p>
        </div>

        <div className="sidebar-actions">
          <button type="button" className="btn-ghost" onClick={clearChat}>
            Clear chat
          </button>
          <button type="button" className="btn-ghost" onClick={onLogout}>
            Log out
          </button>
        </div>
      </aside>

      <main className="chat-main">
        <header className="chat-header">
          <div>
            <h2>FinSolve AI Assistant</h2>
            <p>Ask questions within your authorized document scope.</p>
          </div>
        </header>

        <div className="message-list" aria-live="polite">
          {messages.length === 0 && !loading ? (
            <div className="empty-state">
              <p>Hello, {session.username}</p>
              {questions.length > 0 ? (
                <div className="example-questions">
                  {questions.map((question) => (
                    <button
                      key={question}
                      type="button"
                      className="btn-ghost"
                      onClick={() => void ask(question)}
                    >
                      {question}
                    </button>
                  ))}
                </div>
              ) : null}
              <p>
                Pick a question or type your own. Only HR and C-level may see
                the salaries of a whole department.
              </p>
            </div>
          ) : null}

          {messages.map((message) => (
            <article
              key={message.id}
              className={`message message-${message.role}`}
            >
              <div className="message-meta">
                {message.role === "user" ? "You" : "Assistant"}
              </div>
              <div className="message-body">{message.content}</div>
              {message.role === "assistant" &&
              message.sources &&
              message.sources.length > 0 ? (
                <details className="sources">
                  <summary>Sources</summary>
                  <ul>
                    {message.sources.map((source) => (
                      <li key={source}>{source}</li>
                    ))}
                  </ul>
                </details>
              ) : null}
              {message.feedbackToken ? (
                <FeedbackButtons
                  accessToken={session.accessToken}
                  feedbackToken={message.feedbackToken}
                />
              ) : null}
            </article>
          ))}

          {loading ? (
            <div className="loading-row">
              <span className="spinner" aria-hidden />
              <span>
                {messages.at(-1)?.role === "assistant" &&
                messages.at(-1)?.content
                  ? "Generating…"
                  : "Retrieving authorized data…"}
              </span>
              <button
                type="button"
                className="btn-ghost btn-compact"
                onClick={cancelRequest}
              >
                Cancel request
              </button>
            </div>
          ) : null}

          <div ref={bottomRef} />
        </div>

        {(error || info) && (
          <div className="status-bar">
            {error ? (
              <p className="form-error" role="alert">
                {error}
              </p>
            ) : null}
            {info ? <p className="form-info">{info}</p> : null}
          </div>
        )}

        <form className="composer" onSubmit={handleSubmit}>
          <label className="sr-only" htmlFor="chat-input">
            Message
          </label>
          <textarea
            id="chat-input"
            rows={2}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question about FinSolve…"
            disabled={loading}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void ask(input.trim());
              }
            }}
          />
          <button
            className="btn-primary"
            type="submit"
            disabled={loading || !input.trim()}
          >
            Send
          </button>
        </form>
      </main>
    </div>
  );
}
