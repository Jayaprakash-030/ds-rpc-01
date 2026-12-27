export type ChatRole = "user" | "assistant" | "system";

export interface ChatHistoryMessage {
  role: string;
  content: string;
}

export interface LoginResponse {
  access_token: string;
  token_type: string;
}

export interface DemoLoginResponse extends LoginResponse {
  /** The sample employee the visitor becomes */
  name: string;
}

/** The roles that can be tried without a password. Empty when the backend has this turned off. */
export interface DemoResponse {
  roles: string[];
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
  feedback_token?: string;
}

export interface FeedbackRequest {
  feedback_token: string;
  helpful: boolean;
  comment: string;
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
  /** Comes with a finished answer when the backend can save a rating for it. */
  feedbackToken?: string;
}
