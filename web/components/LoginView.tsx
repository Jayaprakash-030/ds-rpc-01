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
import { roleInfo } from "@/lib/roles";
import type { AuthSession } from "@/lib/types";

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
      const { access_token, name } = await demoLogin(role);
      const session: AuthSession = {
        accessToken: access_token,
        username: name,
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
            Ask about the company’s documents and HR data. You only get answers
            your role may see.
          </p>
        </header>

        {waking ? (
          <p className="login-lede" role="status">
            Waking up the server. This takes a few seconds…
          </p>
        ) : null}

        {demoRoles.length > 0 ? (
          <section className="login-demo" aria-labelledby="demo-title">
            <h2 id="demo-title">Try it without a password</h2>
            <p>
              Pick a role, ask a question, then ask the same one in another
              role. The answer depends on what that role may see.
            </p>
            {demoRoles.map((role) => (
              <button
                key={role}
                type="button"
                className="btn-ghost btn-role"
                disabled={loading}
                onClick={() => void handleDemo(role)}
              >
                <span>{roleInfo(role).label}</span>
                <small>{roleInfo(role).sees}</small>
              </button>
            ))}
            <p>
              Every role can also read the employee handbook. The company and
              its people are made up.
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
