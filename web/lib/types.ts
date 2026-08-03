export type ChatRole = "user" | "assistant" | "system";

export interface ChatHistoryMessage {
  role: string;
  content: string;
}

export interface LoginResponse {
  access_token: string;
  token_type: string;
}

export interface ProfileResponse {
  message: string;
  role: string;
}

export interface ChatRequest {
  message: string;
  history: ChatHistoryMessage[];
}

export interface ChatResponse {
  answer: string;
  sources: string[];
  role: string;
}

export interface AuthSession {
  accessToken: string;
  username: string;
  role: string;
}

export interface UiMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: string[];
}
