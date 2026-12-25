"use client";

import { FormEvent, useEffect, useState } from "react";
import {
  demoLogin,
  errorMessage,
  fetchDemoRoles,
  fetchProfile,
  login,
} from "@/lib/api";
import { saveSession } from "@/lib/auth";
import type { AuthSession } from "@/lib/types";

const DEMO_BUTTONS: Record<string, string> = {
  hr: "Try as HR",
  engineering: "Try as engineer",
};

interface LoginViewProps {
  onSuccess: (session: AuthSession) => void;
}

export function LoginView({ onSuccess }: LoginViewProps) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [demoRoles, setDemoRoles] = useState<string[]>([]);
  const [waking, setWaking] = useState(false);

  // A hosted backend goes to sleep when nobody uses it. Asking for the demo roles
  // as soon as the page opens also wakes it up, so the first login is quicker.
  useEffect(() => {
    const timer = setTimeout(() => setWaking(true), 1500);
    fetchDemoRoles()
      .then(setDemoRoles)
      .catch(() => {}) // the login form works without the buttons
      .finally(() => {
        clearTimeout(timer);
        setWaking(false);
      });
    return () => clearTimeout(timer);
  }, []);

  async function handleDemo(role: string) {
    setLoading(true);
    setError(null);
    try {
      const { access_token } = await demoLogin(role);
      const session: AuthSession = {
        accessToken: access_token,
        username: "Demo visitor",
        role,
      };
      saveSession(session);
      onSuccess(session);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }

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

        {waking ? (
          <p className="login-lede" role="status">
            Waking up the server. This takes a few seconds…
          </p>
        ) : null}

        {demoRoles.length > 0 ? (
          <section className="login-demo" aria-label="Try it without a password">
            {demoRoles.map((role) => (
              <button
                key={role}
                type="button"
                className="btn-primary"
                disabled={loading}
                onClick={() => void handleDemo(role)}
              >
                {DEMO_BUTTONS[role] ?? `Try as ${role}`}
              </button>
            ))}
            <p>
              Ask both the same question, like “What is the average salary in
              Sales?”, and compare the answers.
            </p>
          </section>
        ) : null}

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
