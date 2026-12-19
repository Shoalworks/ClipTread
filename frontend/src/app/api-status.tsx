"use client";

import { useEffect, useState } from "react";
import { API_URL } from "@/lib/api";

type Status =
  | { state: "loading" }
  | { state: "ok"; version: string }
  | { state: "error"; message: string };

export function ApiStatus() {
  const [status, setStatus] = useState<Status>({ state: "loading" });

  useEffect(() => {
    fetch(`${API_URL}/health`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<{ status: string; version: string }>;
      })
      .then((body) => setStatus({ state: "ok", version: body.version }))
      .catch((err: Error) => setStatus({ state: "error", message: err.message }));
  }, []);

  if (status.state === "loading") return <p>Checking backend…</p>;
  if (status.state === "error") {
    return (
      <p>
        Backend not reachable at <code>{API_URL}</code> ({status.message}). Start
        it with <code>cd backend &amp;&amp; uv run fastapi dev</code>.
      </p>
    );
  }
  return (
    <p>
      Backend is up (version <code>{status.version}</code>).
    </p>
  );
}
