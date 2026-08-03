"use client";

import { FormEvent, useState } from "react";
import { errorMessage, fetchProfile, login } from "@/lib/api";
import { saveSession } from "@/lib/auth";
import type { AuthSession } from "@/lib/types";

interface LoginViewProps {
  onSuccess: (session: AuthSession) => void;
}

export function LoginView({ onSuccess }: LoginViewProps) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!username.trim() || !password) {
      setError("Enter your username and password.");
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const { access_token } = await login(username.trim(), password);
      const profile = await fetchProfile(access_token);
      const session: AuthSession = {
        accessToken: access_token,
        username: username.trim(),
        role: profile.role,
      };
      saveSession(session);
      onSuccess(session);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="login-shell">
      <div className="login-atmosphere" aria-hidden />
      <div className="login-panel">
        <header className="login-brand">
          <p className="brand-mark">FinSolve</p>
          <h1>Secure Chat</h1>
          <p className="login-lede">
            Internal RBAC assistant for portfolio and job-description knowledge.
          </p>
        </header>

        <form className="login-form" onSubmit={handleSubmit}>
          <label className="field">
            <span>Username</span>
            <input
              autoComplete="username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              disabled={loading}
              required
            />
          </label>
          <label className="field">
            <span>Password</span>
            <input
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              disabled={loading}
              required
            />
          </label>

          {error ? (
            <p className="form-error" role="alert">
              {error}
            </p>
          ) : null}

          <button className="btn-primary" type="submit" disabled={loading}>
            {loading ? "Signing in…" : "Sign in"}
          </button>
        </form>
      </div>
    </div>
  );
}
