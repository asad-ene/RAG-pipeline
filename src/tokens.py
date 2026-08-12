"""
Token encode/decode used by both chunkers.

Tries tiktoken's cl100k_base first (matches most OpenAI/Groq-served
models closely enough for chunk sizing purposes). tiktoken downloads
its vocab file on first use — if that network call fails (blocked
sandbox, offline machine, etc.), falls back to a whitespace-based
approximation so the pipeline still runs. On your own machine with
normal internet access, tiktoken will work and download once, then
cache locally — no code change needed.
"""
try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")

    def encode(text: str) -> list:
        return _enc.encode(text)

    def decode(tokens: list) -> str:
        return _enc.decode(tokens)

except Exception as e:
    print(f"[tokens.py] tiktoken unavailable ({e.__class__.__name__}), "
          f"falling back to whitespace-token approximation.")

    def encode(text: str) -> list:
        return text.split()  # each "token" here is a whitespace-split word

    def decode(tokens: list) -> str:
        return " ".join(tokens)
