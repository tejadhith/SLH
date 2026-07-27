"""Connectivity check for the chosen backend. Run: PYTHONPATH=src python scripts/smoke.py"""
from backend import Client


def main():
    c = Client()
    print(f"backend={c.backend}  model={c.model}  base={c.base_url}")
    r = c.chat(
        [{"role": "user", "content": "Reply with exactly one word: pong"}],
        max_tokens=16,
    )
    print("reply:", repr(r.text.strip()))
    print("stop:", r.stop, " usage:", r.usage)


if __name__ == "__main__":
    main()
