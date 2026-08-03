"use client";

import { useEffect, useState } from "react";
import { clearSession, loadSession } from "@/lib/auth";
import type { AuthSession } from "@/lib/types";
import { ChatView } from "./ChatView";
import { LoginView } from "./LoginView";

export function AppShell() {
  const [session, setSession] = useState<AuthSession | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    setSession(loadSession());
    setReady(true);
  }, []);

  function handleLogout() {
    clearSession();
    setSession(null);
  }

  function handleSessionExpired() {
    clearSession();
    setSession(null);
  }

  if (!ready) {
    return (
      <div className="boot-shell">
        <p className="brand-mark">FinSolve</p>
        <p>Loading…</p>
      </div>
    );
  }

  if (!session) {
    return <LoginView onSuccess={setSession} />;
  }

  return (
    <ChatView
      session={session}
      onLogout={handleLogout}
      onSessionExpired={handleSessionExpired}
    />
  );
}
