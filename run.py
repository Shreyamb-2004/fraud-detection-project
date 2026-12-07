"""Single-command launcher for the SentinelPay Fraud Detection web application."""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn


def open_browser_delayed(url: str, delay: float = 1.2) -> None:
    """Open the user's default browser shortly after Uvicorn starts."""
    time.sleep(delay)
    webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Fraud Detection web app.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Thread(target=open_browser_delayed, args=(url,), daemon=True).start()

    print(f"Starting Fraud Detection Web App at {url}")
    print(f"API documentation available at {url}/docs")
    uvicorn.run("backend.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
