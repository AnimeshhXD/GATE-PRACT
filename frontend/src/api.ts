export const API = import.meta.env.VITE_API_URL || "http://localhost:8000/api";
const TOKEN_KEY = "access_token";
export const AUTH_SESSION_EXPIRED_EVENT = "auth:session-expired";

export function setAccessToken(token: string) {
  sessionStorage.setItem(TOKEN_KEY, token);
}

export function clearAccessToken() {
  sessionStorage.removeItem(TOKEN_KEY);
}

export function hasAccessToken() {
  return Boolean(sessionStorage.getItem(TOKEN_KEY));
}

export async function request<T>(
  path: string,
  init?: RequestInit,
  options: { authenticated?: boolean } = {},
): Promise<T> {
  const headers = new Headers(init?.headers);
  headers.set("Content-Type", "application/json");
  if (options.authenticated !== false) {
    const token = sessionStorage.getItem(TOKEN_KEY);
    if (token) headers.set("Authorization", `Bearer ${token}`);
  }

  const response = await fetch(`${API}${path}`, {
    ...init,
    headers,
  });
  if (response.status === 401) {
    clearAccessToken();
    window.dispatchEvent(new Event(AUTH_SESSION_EXPIRED_EVENT));
  }
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      detail = body.detail || detail;
    } catch {
      detail = `${detail}: ${response.statusText}`;
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export async function requestImage(path: string): Promise<string> {
  const headers = new Headers();
  const token = sessionStorage.getItem(TOKEN_KEY);
  if (token) headers.set("Authorization", `Bearer ${token}`);

  const response = await fetch(`${API}${path}`, { headers });
  if (response.status === 401) {
    clearAccessToken();
    window.dispatchEvent(new Event(AUTH_SESSION_EXPIRED_EVENT));
  }
  if (!response.ok) throw new Error(`Image request failed (${response.status})`);
  return URL.createObjectURL(await response.blob());
}

export type LoginResponse = {
  access_token: string;
  token_type: string;
  expires_in: number;
};

export function login(password: string) {
  return request<LoginResponse>(
    "/login",
    { method: "POST", body: JSON.stringify({ password }) },
    { authenticated: false },
  );
}

export type Question = {
  id: string;
  number: number;
  subject: string;
  topic: string;
  subtopic: string;
  question_type: "MCQ" | "MSQ" | "NAT";
  marks: number;
  stem: string;
  options: Record<string, string>;
  response: string | string[] | null;
  visited: boolean;
  marked_for_review: boolean;
  state: "not_visited" | "not_answered" | "answered" | "marked" | "answered_marked";
};

export type Attempt = {
  id: string;
  mode: string;
  status: string;
  duration_seconds: number;
  remaining_seconds: number;
  questions: Question[];
};
