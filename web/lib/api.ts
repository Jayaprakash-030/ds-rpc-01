import type {
  ChatRequest,
  ChatResponse,
  DemoLoginResponse,
  DemoResponse,
  FeedbackRequest,
  LoginResponse,
  ProfileResponse,
} from "./types";

const DEFAULT_API_URL = "http://localhost:8000";
export const REQUEST_TIMEOUT_MS = 30_000;

export function getApiBaseUrl(): string {
  return (
    process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || DEFAULT_API_URL
  );
}

export class ApiError extends Error {
  status?: number;
  kind: "auth" | "timeout" | "network" | "http" | "abort" | "parse";

  constructor(
    message: string,
    kind: ApiError["kind"],
    status?: number,
  ) {
    super(message);
    this.name = "ApiError";
    this.kind = kind;
    this.status = status;
  }
}

function basicAuthHeader(username: string, password: string): string {
  const credentials =
    typeof btoa === "function"
      ? btoa(`${username}:${password}`)
      : Buffer.from(`${username}:${password}`).toString("base64");
  return `Basic ${credentials}`;
}

async function parseJson<T>(response: Response): Promise<T> {
  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError("Unexpected response from server.", "parse", response.status);
  }
}

/** The API's own explanation, like "The limit is 4,000.", if it sent one. */
async function failureText(response: Response): Promise<string> {
  const body = await response.json().catch(() => null);
  return typeof body?.detail === "string"
    ? body.detail
    : `Chat request failed (${response.status}).`;
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs = REQUEST_TIMEOUT_MS,
  externalSignal?: AbortSignal,
): Promise<Response> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort("timeout"), timeoutMs);

  const onExternalAbort = () => controller.abort("cancel");
  if (externalSignal) {
    if (externalSignal.aborted) {
      clearTimeout(timeoutId);
      throw new ApiError("Request canceled.", "abort");
    }
    externalSignal.addEventListener("abort", onExternalAbort, { once: true });
  }

  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } catch {
    if (controller.signal.aborted) {
      const reason = controller.signal.reason;
      if (reason === "timeout") {
        throw new ApiError(
          "Request timed out. The server is still working or unavailable.",
          "timeout",
        );
      }
      throw new ApiError("Request canceled.", "abort");
    }
    throw new ApiError(
      "Unable to reach the API. Check your connection and API URL.",
      "network",
    );
  } finally {
    clearTimeout(timeoutId);
    externalSignal?.removeEventListener("abort", onExternalAbort);
  }
}

export async function login(
  username: string,
  password: string,
  signal?: AbortSignal,
): Promise<LoginResponse> {
  const response = await fetchWithTimeout(
    `${getApiBaseUrl()}/login`,
    {
      method: "POST",
      headers: {
        Authorization: basicAuthHeader(username, password),
      },
    },
    REQUEST_TIMEOUT_MS,
    signal,
  );

  if (!response.ok) {
    throw new ApiError(
      "Login failed. Check your credentials and try again.",
      "auth",
      response.status,
    );
  }

  const data = await parseJson<LoginResponse>(response);
  if (!data.access_token) {
    throw new ApiError(
      "Login failed. Check your credentials and try again.",
      "auth",
      response.status,
    );
  }
  return data;
}

/** Which roles can be tried without a password. */
export async function fetchDemoRoles(): Promise<string[]> {
  const response = await fetchWithTimeout(`${getApiBaseUrl()}/demo`, {
    method: "GET",
  });
  if (!response.ok) return [];
  return (await parseJson<DemoResponse>(response)).roles;
}

export async function demoLogin(role: string): Promise<DemoLoginResponse> {
  const response = await fetchWithTimeout(`${getApiBaseUrl()}/demo/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ role }),
  });
  if (!response.ok) {
    throw new ApiError(
      "The demo couldn't start. Please try again in a minute.",
      "http",
      response.status,
    );
  }
  return parseJson<DemoLoginResponse>(response);
}

export async function fetchProfile(
  accessToken: string,
  signal?: AbortSignal,
): Promise<ProfileResponse> {
  const response = await fetchWithTimeout(
    `${getApiBaseUrl()}/test`,
    {
      method: "GET",
      headers: {
        Authorization: `Bearer ${accessToken}`,
      },
    },
    REQUEST_TIMEOUT_MS,
    signal,
  );

  if (!response.ok) {
    throw new ApiError(
      "Could not load your profile. Please log in again.",
      response.status === 401 ? "auth" : "http",
      response.status,
    );
  }

  return parseJson<ProfileResponse>(response);
}

export async function sendChat(
  accessToken: string,
  body: ChatRequest,
  signal?: AbortSignal,
): Promise<ChatResponse> {
  const response = await fetchWithTimeout(
    `${getApiBaseUrl()}/chat`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${accessToken}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(body),
    },
    REQUEST_TIMEOUT_MS,
    signal,
  );

  if (!response.ok) {
    if (response.status === 401) {
      throw new ApiError(
        "Session expired. Please log in again.",
        "auth",
        response.status,
      );
    }
    throw new ApiError(
      await failureText(response),
      "http",
      response.status,
    );
  }

  return parseJson<ChatResponse>(response);
}

export type ChatStreamHandlers = {
  onToken?: (content: string) => void;
  onSources?: (sources: string[]) => void;
  onDone?: (role: string, feedbackToken?: string) => void;
};

/** Stream POST /chat/stream (SSE). Keeps non-streaming sendChat intact. */
export async function sendChatStream(
  accessToken: string,
  body: ChatRequest,
  handlers: ChatStreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  // Streaming can exceed the normal request timeout; abort still works via signal.
  const response = await fetchWithTimeout(
    `${getApiBaseUrl()}/chat/stream`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${accessToken}`,
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify(body),
    },
    120_000,
    signal,
  );

  if (!response.ok) {
    if (response.status === 401) {
      throw new ApiError(
        "Session expired. Please log in again.",
        "auth",
        response.status,
      );
    }
    throw new ApiError(
      await failureText(response),
      "http",
      response.status,
    );
  }

  if (!response.body) {
    throw new ApiError("No response body from stream.", "parse");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sep: number;
    while ((sep = buffer.indexOf("\n\n")) !== -1) {
      const rawEvent = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);

      let eventName = "message";
      const dataLines: string[] = [];
      for (const line of rawEvent.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (!dataLines.length) continue;

      let data: Record<string, unknown>;
      try {
        data = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
      } catch {
        continue;
      }

      if (eventName === "token" && typeof data.content === "string") {
        handlers.onToken?.(data.content);
      } else if (eventName === "sources" && Array.isArray(data.sources)) {
        handlers.onSources?.(
          data.sources.filter((s): s is string => typeof s === "string"),
        );
      } else if (eventName === "done") {
        handlers.onDone?.(
          typeof data.role === "string" ? data.role : "",
          typeof data.feedback_token === "string"
            ? data.feedback_token
            : undefined,
        );
      } else if (eventName === "error") {
        const detail =
          typeof data.detail === "string"
            ? data.detail
            : "Chat service temporarily unavailable. Please try again.";
        throw new ApiError(detail, "http");
      }
    }
  }
}

/** Save a thumbs up or down. Sending again for the same answer replaces the rating. */
export async function sendFeedback(
  accessToken: string,
  body: FeedbackRequest,
): Promise<void> {
  const response = await fetchWithTimeout(`${getApiBaseUrl()}/feedback`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${accessToken}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });

  if (response.status === 401) {
    throw new ApiError(
      "Session expired. Please log in again.",
      "auth",
      response.status,
    );
  }
  if (!response.ok) {
    throw new ApiError(
      "Couldn't save your rating. Please try again.",
      "http",
      response.status,
    );
  }
}

export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    return error.message;
  }
  if (error instanceof Error) {
    return error.message;
  }
  return "Something went wrong. Please try again.";
}
