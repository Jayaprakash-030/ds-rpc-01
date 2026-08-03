import type {
  ChatRequest,
  ChatResponse,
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
      `Chat request failed (${response.status}).`,
      "http",
      response.status,
    );
  }

  return parseJson<ChatResponse>(response);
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
