"use client";

import { useState, useRef, useEffect } from "react";
import { Conversation, Sidebar, ChatHeader, MessageList, ChatInput } from "./components/ChatUI";

const STORAGE_KEY = "lab-manual-conversations";

function newConversation(): Conversation {
  return { id: crypto.randomUUID(), title: "New chat", messages: [] };
}

export default function Home() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  // Load saved conversations on mount. Client-side only (useEffect, not
  // the useState initializer) because localStorage doesn't exist during
  // Next.js's server-side render pass.
  useEffect(() => {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored) {
      try {
        const parsed: Conversation[] = JSON.parse(stored);
        if (parsed.length > 0) {
          setConversations(parsed);
          setActiveId(parsed[0].id);
          return;
        }
      } catch {
        // corrupted storage - fall through to a fresh conversation
      }
    }
    const first = newConversation();
    setConversations([first]);
    setActiveId(first.id);
  }, []);

  useEffect(() => {
    if (conversations.length > 0) {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations));
    }
  }, [conversations]);

  const active = conversations.find((c) => c.id === activeId) ?? null;

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [active?.messages, loading]);

  function startNewChat() {
    const conv = newConversation();
    setConversations((prev) => [conv, ...prev]);
    setActiveId(conv.id);
    setInput("");
    setSidebarOpen(false);
  }

  function selectChat(id: string) {
    setActiveId(id);
    setSidebarOpen(false);
  }

  function deleteChat(id: string, e: React.MouseEvent) {
    e.stopPropagation();
    setConversations((prev) => {
      const next = prev.filter((c) => c.id !== id);
      if (id === activeId) {
        if (next.length > 0) {
          setActiveId(next[0].id);
        } else {
          const fresh = newConversation();
          setActiveId(fresh.id);
          return [fresh];
        }
      }
      return next;
    });
  }

  async function handleUpload(file: File) {
    setUploading(true);
    try {
      const form = new FormData();
      form.append("file", file);

      const res = await fetch("/api/upload", { method: "POST", body: form });
      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.error || `Upload failed (${res.status})`);
      }

      // New conversation scoped to this document — keeps uploads
      // isolated per chat, matching how the backend keeps sessions
      // private and queried alone.
      const conv: Conversation = {
        id: crypto.randomUUID(),
        title: file.name,
        messages: [
          {
            role: "assistant",
            content: `Loaded "${data.filename}" (${data.chunk_count} chunks). Ask me anything about it.`,
          },
        ],
        sessionId: data.session_id,
        sessionFilename: data.filename,
      };
      setConversations((prev) => [conv, ...prev]);
      setActiveId(conv.id);
      setSidebarOpen(false);
    } catch (err) {
      const conv = newConversation();
      conv.messages.push({
        role: "assistant",
        content:
          err instanceof Error
            ? `Couldn't upload that file: ${err.message}`
            : "Couldn't upload that file.",
      });
      setConversations((prev) => [conv, ...prev]);
      setActiveId(conv.id);
    } finally {
      setUploading(false);
    }
  }

  function clearSession() {
    if (!activeId) return;
    setConversations((prev) =>
      prev.map((c) =>
        c.id === activeId ? { ...c, sessionId: undefined, sessionFilename: undefined } : c
      )
    );
  }

  async function sendMessage() {
    const query = input.trim();
    if (!query || loading || !activeId) return;

    const currentId = activeId;
    setConversations((prev) =>
      prev.map((c) =>
        c.id === currentId
          ? {
              ...c,
              messages: [...c.messages, { role: "user" as const, content: query }],
              title: c.title === "New chat" ? query.slice(0, 40) : c.title,
            }
          : c
      )
    );
    setInput("");
    setLoading(true);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, session_id: active?.sessionId }),
      });

      if (!res.ok) throw new Error(`Backend returned ${res.status}`);
      const data = await res.json();

      setConversations((prev) =>
        prev.map((c) =>
          c.id === currentId
            ? {
                ...c,
                messages: [
                  ...c.messages,
                  { role: "assistant" as const, content: data.answer, sources: data.sources },
                ],
              }
            : c
        )
      );
    } catch (err) {
      setConversations((prev) =>
        prev.map((c) =>
          c.id === currentId
            ? {
                ...c,
                messages: [
                  ...c.messages,
                  {
                    role: "assistant" as const,
                    content:
                      "Couldn't reach the backend. Make sure your Python API server is running and NEXT_PUBLIC/API route is wired up.",
                  },
                ],
              }
            : c
        )
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app-shell">
      <Sidebar
        conversations={conversations}
        activeId={activeId}
        open={sidebarOpen}
        onSelect={selectChat}
        onNew={startNewChat}
        onDelete={deleteChat}
        onCloseBackdrop={() => setSidebarOpen(false)}
        onFileSelected={handleUpload}
        uploading={uploading}
      />

      <div className="app">
        <ChatHeader
          onToggleSidebar={() => setSidebarOpen((v) => !v)}
          sessionFilename={active?.sessionFilename}
          onClearSession={clearSession}
        />
        <MessageList conversation={active} loading={loading} bottomRef={bottomRef} />
        <ChatInput
          input={input}
          setInput={setInput}
          loading={loading}
          disabled={!active}
          onSend={sendMessage}
        />
      </div>
    </div>
  );
}
