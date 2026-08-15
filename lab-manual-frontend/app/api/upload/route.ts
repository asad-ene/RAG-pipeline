import { NextRequest, NextResponse } from "next/server";

// Proxies to POST /upload on the Python backend (see api.py). Kept as
// a separate route from /api/chat since this one handles multipart
// form data (a file) instead of JSON.
const BACKEND_UPLOAD_URL =
  process.env.BACKEND_UPLOAD_URL || "http://localhost:8000/upload";

export async function POST(req: NextRequest) {
  const incomingForm = await req.formData();
  const file = incomingForm.get("file");

  if (!file || !(file instanceof Blob)) {
    return NextResponse.json({ error: "No file provided" }, { status: 400 });
  }

  // Re-wrap into a fresh FormData to forward to the Python backend —
  // can't just forward the original request body as-is through fetch.
  const forwardForm = new FormData();
  forwardForm.append("file", file, (file as File).name ?? "upload.pdf");

  try {
    const res = await fetch(BACKEND_UPLOAD_URL, {
      method: "POST",
      body: forwardForm,
    });

    const data = await res.json();

    if (!res.ok) {
      return NextResponse.json(
        { error: data.detail || `Backend error: ${res.status}` },
        { status: res.status }
      );
    }

    return NextResponse.json(data);
  } catch (err) {
    return NextResponse.json(
      { error: "Could not reach backend. Is your Python API server running?" },
      { status: 502 }
    );
  }
}
