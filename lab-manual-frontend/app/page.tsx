"use client";

import { useState, useRef, useEffect } from "react";

type Source = { page: number; section: string };
type ChatMessage = {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
};

export default function Home() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function sendMessage() {
    const query = input.trim();
    if (!query || loading) return;

    setMessages((prev) => [...prev, { role: "user", content: query }]);
    setInput("");
    setLoading(true);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });

      if (!res.ok) throw new Error(`Backend returned ${res.status}`);
      const data = await res.json();

      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: data.answer, sources: data.sources },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content:
            "Couldn't reach the backend. Make sure your Python API server is running and NEXT_PUBLIC/API route is wired up.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Enter") sendMessage();
  }

  return (
    <div className="app">
      <div className="header">
        <svg
          className="logo-mark"
          viewBox="0 0 24 24"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
        >
          {/* Gauge dial with a redline needle — nods to the engine
              instrumentation this assistant is built on top of. */}
          <circle cx="12" cy="12" r="9" stroke="currentColor" strokeOpacity="0.25" strokeWidth="1.5" />
          <path d="M12 12 L17 7.5" strokeWidth="2" strokeLinecap="round" />
          <circle cx="12" cy="12" r="1.6" fill="var(--accent)" stroke="none" />
        </svg>
        <span className="header-title">
          Lab Manual <span className="dim">Assistant</span>
        </span>
      </div>

      <div className="messages">
        {messages.length === 0 && (
          <div className="empty-state">
            Ask a question about the lab manual to get started.
          </div>
        )}

        {messages.map((m, i) => (
          <div key={i} className={`message ${m.role}`}>
            <div className="bubble">{m.content}</div>
            {m.sources && m.sources.length > 0 && (
              <div className="sources">
                Sources:{" "}
                {m.sources
                  .map((s) => `p.${s.page} ${s.section || ""}`.trim())
                  .join(" · ")}
              </div>
            )}
          </div>
        ))}

        {loading && <div className="typing">Thinking…</div>}
        <div ref={bottomRef} />
      </div>

      <div className="input-row">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask about the lubrication system, cooling system..."
          disabled={loading}
        />
        <button onClick={sendMessage} disabled={loading || !input.trim()}>
          Send
        </button>
      </div>
    </div>
  );
}
