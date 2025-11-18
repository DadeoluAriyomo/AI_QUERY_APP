# app.py
# Flask backend for ARIYOMO_23CG034041_AI_QUERY_APP
# Python 3.12

import os
import sqlite3
import json
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, g
import requests

# Load environment variables
load_dotenv()

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "queries.db"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["DATABASE"] = str(DB_PATH)


# -----------------------------
# DATABASE HELPERS
# -----------------------------

def get_db():
    db = getattr(g, "_database", None)
    if db is None:
        db = g._database = sqlite3.connect(app.config["DATABASE"])
        db.row_factory = sqlite3.Row
    return db


@app.teardown_appcontext
def close_connection(exception):
    db = getattr(g, "_database", None)
    if db is not None:
        db.close()


def init_db():
    db = get_db()
    cursor = db.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS queries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            answer TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.commit()


# Initialize DB on startup
with app.app_context():
    init_db()


# -----------------------------
# GEMINI API HELPER
# -----------------------------

def clean_markdown(text: str) -> str:
    """Remove common markdown formatting like **bold**, *italic*, etc."""
    import re
    # Remove bold: **text** -> text
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    # Remove italic: *text* -> text
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    # Remove bold (alt): __text__ -> text
    text = re.sub(r'__(.+?)__', r'\1', text)
    # Remove italic (alt): _text_ -> text
    text = re.sub(r'_(.+?)_', r'\1', text)
    # Remove code backticks: `text` -> text
    text = re.sub(r'`([^`]+)`', r'\1', text)
    return text


def call_gemini_api(prompt_text: str) -> str:
    if not GEMINI_API_KEY:
        return "ERROR: GEMINI_API_KEY not set."

    model = GEMINI_MODEL  # e.g. "gemini-2.5-flash"

    # Prefer v1 (this workspace's key supports v1); keep fallbacks for compatibility.
    endpoints = [
        f"https://generativelanguage.googleapis.com/v1/models/{model}:generateContent",
        f"https://generativelanguage.googleapis.com/v1beta1/models/{model}:generateContent",
        f"https://generativelanguage.googleapis.com/v1beta2/models/{model}:generate",
    ]

    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 512},
    }

    headers = {"Content-Type": "application/json"}

    def _extract_text(data: dict) -> str | None:
        if not isinstance(data, dict):
            return None
        # Modern shape: candidates -> content -> parts[].text
        if "candidates" in data and data["candidates"]:
            cand = data["candidates"][0]
            if isinstance(cand, dict):
                content = cand.get("content") or cand.get("message")
                if isinstance(content, dict):
                    parts = content.get("parts") or []
                    if parts and isinstance(parts[0], dict) and "text" in parts[0]:
                        return parts[0]["text"]
                if "text" in cand and isinstance(cand["text"], str):
                    return cand["text"]
                if "content" in cand and isinstance(cand["content"], str):
                    return cand["content"]

        # Older shape: output -> list with text/content
        if "output" in data and isinstance(data["output"], list):
            collected = []
            for item in data["output"]:
                if isinstance(item, dict):
                    if "content" in item and isinstance(item["content"], str):
                        collected.append(item["content"])
                    if "text" in item and isinstance(item["text"], str):
                        collected.append(item["text"])
            if collected:
                return "\n".join(collected).strip()

        # Fallback keys
        for key in ("response", "responses"):
            if key in data:
                val = data[key]
                if isinstance(val, str):
                    return val
                if isinstance(val, dict) and "content" in val and isinstance(val["content"], str):
                    return val["content"]

        return None

    last_error = None
    for url in endpoints:
        try:
            resp = requests.post(url, params={"key": GEMINI_API_KEY} if GEMINI_API_KEY else None, headers=headers, json=payload, timeout=30)
        except requests.RequestException as e:
            last_error = f"Network error contacting {url}: {e}"
            continue

        if resp.status_code == 404:
            last_error = f"404 from {url}: endpoint not found"
            continue

        if resp.status_code != 200:
            try:
                body = resp.text
            except Exception:
                body = "(unable to read response body)"
            return f"ERROR: Gemini API returned {resp.status_code} from {url}: {body}"

        try:
            data = resp.json()
        except Exception as e:
            return f"ERROR: Could not decode JSON response from {url}: {e}"

        text = _extract_text(data)
        if text:
            return clean_markdown(text)

        # Return raw JSON if parsing didn't yield text
        return json.dumps(data)

    if last_error:
        return f"ERROR: All Gemini endpoints failed. Last error: {last_error}"
    return "ERROR: All Gemini endpoints failed with unknown errors."



# -----------------------------
# ROUTES
# -----------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json() or {}
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"ok": False, "error": "No question provided."}), 400

    # Query Gemini
    answer = call_gemini_api(question)

    # Save to SQLite
    db = get_db()
    cursor = db.cursor()
    cursor.execute("INSERT INTO queries (question, answer) VALUES (?, ?)", (question, answer))
    db.commit()

    return jsonify({"ok": True, "answer": answer})


# -----------------------------
# DEBUG LOCAL SERVER
# -----------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=True)
