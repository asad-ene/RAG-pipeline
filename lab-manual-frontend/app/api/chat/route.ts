import { NextRequest, NextResponse } from "next/server";

// This route expects a Python backend (e.g. FastAPI wrapping
// llm_generate.py's generate_answer()) running separately and
// exposing POST /chat -> { answer: string, sources: [...] }.
// Not built yet — this is the wiring point for that next step.
const BACKEND_URL = process.env.BACKEND_URL || "http://localhost:8000/chat";

export async function POST(req: NextRequest) {
  const { query, session_id } = await req.json();

  if (!query || typeof query !== "string") {
    return NextResponse.json({ error: "Missing query" }, { status: 400 });
  }

  try {
    const res = await fetch(BACKEND_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, session_id }),
    });

    if (!res.ok) {
      return NextResponse.json(
        { error: `Backend error: ${res.status}` },
        { status: 502 }
      );
    }

    const data = await res.json();
    return NextResponse.json(data);
  } catch (err) {
    return NextResponse.json(
      { error: "Could not reach backend. Is your Python API server running?" },
      { status: 502 }
    );
  }
}