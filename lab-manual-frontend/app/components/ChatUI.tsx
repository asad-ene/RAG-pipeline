import { RefObject } from "react";

// ---------- Types ----------

export type Source = { page: number; section: string };

export type ChatMessage = {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
};

export type Conversation = {
  id: string;
  title: string;
  messages: ChatMessage[];
  sessionId?: string;       // present if this chat is scoped to an uploaded doc
  sessionFilename?: string; // shown as a badge in the header when set
};

// ---------- Sidebar ----------

type SidebarProps = {
  conversations: Conversation[];
  activeId: string | null;
  open: boolean;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string, e: React.MouseEvent) => void;
  onCloseBackdrop: () => void;
  onFileSelected: (file: File) => void;
  uploading: boolean;
};

export function Sidebar({
  conversations,
  activeId,
  open,
  onSelect,
  onNew,
  onDelete,
  onCloseBackdrop,
  onFileSelected,
  uploading,
}: SidebarProps) {
  return (
    <>
      {open && <div className="sidebar-backdrop" onClick={onCloseBackdrop} />}

      <div className={`sidebar ${open ? "open" : ""}`}>
        <button className="new-chat-btn" onClick={onNew}>
          + New chat
        </button>
        <UploadButton onFileSelected={onFileSelected} uploading={uploading} />
        <div className="conversation-list">
          {conversations.map((c) => (
            <div
              key={c.id}
              className={`conversation-item ${c.id === activeId ? "active" : ""}`}
              onClick={() => onSelect(c.id)}
            >
              <span className="conversation-title">{c.title}</span>
              <button
                className="delete-btn"
                onClick={(e) => onDelete(c.id, e)}
                aria-label="Delete chat"
              >
                ×
              </button>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}

// ---------- Upload ----------

type UploadButtonProps = {
  onFileSelected: (file: File) => void;
  uploading: boolean;
};

export function UploadButton({ onFileSelected, uploading }: UploadButtonProps) {
  return (
    <label className={`upload-btn ${uploading ? "uploading" : ""}`}>
      <input
        type="file"
        accept="application/pdf"
        disabled={uploading}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onFileSelected(file);
          e.target.value = ""; // allow re-selecting the same file later
        }}
        hidden
      />
      {uploading ? "Uploading…" : "+ Upload document"}
    </label>
  );
}

// ---------- Header ----------

type ChatHeaderProps = {
  onToggleSidebar: () => void;
  sessionFilename?: string;
  onClearSession?: () => void;
};

export function ChatHeader({ onToggleSidebar, sessionFilename, onClearSession }: ChatHeaderProps) {
  return (
    <div className="header">
      <button
        className="sidebar-toggle"
        onClick={onToggleSidebar}
        aria-label="Toggle chat list"
      >
        <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path
            d="M3 5h14M3 10h14M3 15h14"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinecap="round"
          />
        </svg>
      </button>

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

      {sessionFilename && (
        <span className="doc-badge">
          📄 {sessionFilename}
          {onClearSession && (
            <button
              className="doc-badge-clear"
              onClick={onClearSession}
              aria-label="Stop querying this document"
            >
              ×
            </button>
          )}
        </span>
      )}
    </div>
  );
}

// ---------- Message list ----------

type MessageListProps = {
  conversation: Conversation | null;
  loading: boolean;
  bottomRef: RefObject<HTMLDivElement>;
};

export function MessageList({ conversation, loading, bottomRef }: MessageListProps) {
  return (
    <div className="messages">
      {conversation && conversation.messages.length === 0 && (
        <div className="empty-state">
          Ask a question about the lab manual to get started.
        </div>
      )}

      {conversation?.messages.map((m, i) => (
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
  );
}

// ---------- Chat input ----------

type ChatInputProps = {
  input: string;
  setInput: (v: string) => void;
  loading: boolean;
  disabled: boolean;
  onSend: () => void;
};

export function ChatInput({ input, setInput, loading, disabled, onSend }: ChatInputProps) {
  function handleKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Enter") onSend();
  }

  return (
    <div className="input-row">
      <input
        value={input}
        onChange={(e) => setInput(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder="Ask about the lubrication system, cooling system..."
        disabled={loading || disabled}
      />
      <button onClick={onSend} disabled={loading || !input.trim() || disabled}>
        Send
      </button>
    </div>
  );
}
