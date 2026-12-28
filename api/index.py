from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import html
import math
import os
import re
from flask import Flask, jsonify, request
from groq import Groq
from pypdf import PdfReader

app = Flask(__name__)

# ---------------------------------------------------------
# 1. Pure-Python BM25 + PDF Threat Knowledge RAG (Zero Bloat)
# ---------------------------------------------------------
_RE_WORD   = re.compile(r"\w+")
_RE_THINK  = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_RE_BOLD   = re.compile(r"\*\*(.+?)\*\*")
_RE_ITALIC = re.compile(r"\*(.+?)\*")
_RE_CODE   = re.compile(r"`(.+?)`")
_RE_HEAD   = re.compile(r"^#+\s*")
_RE_UL     = re.compile(r"^[-*•]\s+")
_RE_OL     = re.compile(r"^\d+[.)]\s+")

def _tokenize(text):
    return _RE_WORD.findall(text.lower())

def _chunk_text(text, chunk_size=700, overlap=100):
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            cut = text.rfind("\n", start + chunk_size // 2, end)
            if cut == -1:
                cut = text.rfind(" ", start + chunk_size // 2, end)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks

class FastBM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.doc_freqs = [Counter(d) for d in docs]
        self.doc_lens = [len(d) for d in docs]
        self.n_docs = len(docs)
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        df = Counter()
        for counts in self.doc_freqs:
            for term in counts:
                df[term] += 1
        self.idf = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def scores(self, query_tokens):
        out = []
        for counts, dl in zip(self.doc_freqs, self.doc_lens):
            s = 0.0
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            for q in query_tokens:
                tf = counts.get(q, 0)
                if tf:
                    s += self.idf.get(q, 0.0) * (tf * (self.k1 + 1.0)) / (tf + denom_base)
            out.append(s)
        return out

def _load_pdf_rag():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    candidates = [
        os.path.join(root, "cybershield_threat_knowledge_base.pdf"),
        os.path.join(here, "cybershield_threat_knowledge_base.pdf"),
        os.path.join(os.getcwd(), "cybershield_threat_knowledge_base.pdf"),
    ]
    pdf_path = next((p for p in candidates if os.path.exists(p)), None)
    if not pdf_path:
        return [], None
    reader = PdfReader(pdf_path)
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    chunks = _chunk_text(full_text, chunk_size=700, overlap=100)
    if not chunks:
        return [], None
    return chunks, FastBM25([_tokenize(c) for c in chunks])

PDF_CHUNKS, BM25_INDEX = _load_pdf_rag()
CHUNK_COUNT = len(PDF_CHUNKS)

def retrieve_pdf_context(query, k=3):
    if not PDF_CHUNKS or BM25_INDEX is None:
        return "Threat Knowledge PDF not found in deployment bundle."
    scores = BM25_INDEX.scores(_tokenize(query))
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:min(k, len(PDF_CHUNKS))]
    if not scores or max(scores) == 0:
        top_idx = list(range(min(2, len(PDF_CHUNKS))))
    return "\n\n---\n\n".join(PDF_CHUNKS[i] for i in top_idx)

# ---------------------------------------------------------
# 2. Ultra-Fast Groq 3-Agent Pipeline (Parallel L2/L3)
# ---------------------------------------------------------
SKIP_KEYWORDS = ("whisper", "tts", "guard", "orpheus", "playai", "embed", "compound", "safeguard", "allam", "vision")
_MODEL_CACHE = {"fast": "llama-3.1-8b-instant", "smart": "llama-3.3-70b-versatile", "ready": False}

def _pick_model(candidates, patterns):
    for pat in patterns:
        rx = re.compile(pat, flags=re.IGNORECASE)
        for m in candidates:
            if rx.search(m):
                return m
    return None

def _get_client_and_models():
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key or not api_key.startswith("gsk_"):
        raise ValueError("GROQ_API_KEY missing in Vercel Environment Variables.")
    client = Groq(api_key=api_key, timeout=25.0, max_retries=1)
    if not _MODEL_CACHE["ready"]:
        try:
            all_models = [
                m.id for m in client.models.list().data
                if not any(w in m.id.lower() for w in SKIP_KEYWORDS)
            ]
            llama = [m for m in all_models if "llama" in m.lower()]
            other = [m for m in all_models if "llama" not in m.lower() and "qwen" not in m.lower()]
            pool = (llama + other) or all_models
            if pool:
                _MODEL_CACHE["fast"] = _pick_model(pool, (
                    r"llama-3\.1-8b-instant",
                    r"8b-instant",
                    r"(?:^|[-_/])8b(?:$|[-_/])",
                    r"instant",
                    r"scout",
                    r"(?:^|[-_/])20b(?:$|[-_/])",
                )) or pool[0]
                _MODEL_CACHE["smart"] = _pick_model(pool, (
                    r"llama-3\.3-70b-versatile",
                    r"70b-versatile",
                    r"(?:^|[-_/])70b(?:$|[-_/])",
                    r"maverick",
                    r"(?:^|[-_/])120b(?:$|[-_/])",
                    r"gpt-oss",
                )) or (pool[1] if len(pool) > 1 else pool[0])
            _MODEL_CACHE["ready"] = True
        except Exception:
            pass
    return client, _MODEL_CACHE["fast"], _MODEL_CACHE["smart"]

def _clean_text(text):
    raw = str(text or "")
    cleaned = _RE_THINK.sub("", raw).strip()
    if not cleaned:
        cleaned = raw.replace("<think>", "").replace("</think>", "").strip()
    return cleaned or "No suspicious indicators returned by this agent."

def _call_agent(client, model, system_role, user_prompt, max_tokens):
    resp = client.chat.completions.create(
        model=model,
        temperature=0.1,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": f"You are a {system_role}. Keep your answer concise, structured, and easy to scan."},
            {"role": "user", "content": user_prompt},
        ],
    )
    return _clean_text(resp.choices[0].message.content if resp.choices else "")

ROLE_SCANNER = (
    "Multilingual Cybersecurity Phishing & URL Inspector (understands English, Hindi/Hinglish, and Telugu/Tenglish). "
    "Use the provided Threat Knowledge Base PDF excerpts AND your own intelligence to inspect the message or URL. "
    "Spot fake domains, urgency/fear tactics, UPI/OTP/KYC traps, or APK malware, or confirm if the message is genuine. "
    "Always respond in clear, professional English using 3 to 4 crisp bullet points"
)

ROLE_ANALYST = (
    "Cyber Threat & Social Engineering Analyst. Using the PDF Threat Knowledge Base and Scanner findings, "
    "identify the exact Scam/Threat Category, give a Risk Score (0% to 100%), and explain the attacker's hidden trick in 2 short lines. "
    "Always write your entire response in clear, professional English"
)

ROLE_ADVISOR = (
    "Cybersecurity Safety Advisor. Based on the message, PDF threat patterns, and Scanner findings, "
    "your very first line MUST be exactly one of: 'VERDICT: FAKE / SCAM', 'VERDICT: SUSPICIOUS', or 'VERDICT: SAFE'. "
    "Then give 3 short, actionable safety steps for the user. "
    "Always write your entire response in clear, professional English"
)

# ---------------------------------------------------------
# 3. Markdown & RAG HTML Formatters
# ---------------------------------------------------------
def md_to_html(text):
    if not text:
        return ""
    safe = html.escape(str(text).strip())
    out, in_ul, in_ol = [], False, False

    def fmt(s):
        s = _RE_BOLD.sub(r"<strong style='color:#1b1f1d;'>\1</strong>", s)
        s = _RE_ITALIC.sub(r"<em>\1</em>", s)
        s = _RE_CODE.sub(
            r"<code style='background:#d8cab3;color:#056045;padding:1px 5px;border-radius:4px;font-size:12px;word-break:break-all;'>\1</code>",
            s
        )
        return s

    for raw_line in safe.splitlines():
        line = raw_line.strip()
        if not line:
            if in_ul: out.append("</ul>"); in_ul = False
            if in_ol: out.append("</ol>"); in_ol = False
            continue
        if line.startswith("#"):
            if in_ul: out.append("</ul>"); in_ul = False
            if in_ol: out.append("</ol>"); in_ol = False
            out.append(f"<div style='color:#1b1f1d;font-weight:600;margin:5px 0 2px 0;font-size:13px;'>{fmt(_RE_HEAD.sub('', line))}</div>")
        elif _RE_UL.match(line):
            if in_ol: out.append("</ol>"); in_ol = False
            if not in_ul:
                out.append("<ul style='margin:3px 0 5px 16px;padding:0;list-style-type:disc;'>")
                in_ul = True
            out.append(f"<li style='margin:3px 0;color:#33302c;'>{fmt(_RE_UL.sub('', line))}</li>")
        elif _RE_OL.match(line):
            if in_ul: out.append("</ul>"); in_ul = False
            if not in_ol:
                out.append("<ol style='margin:3px 0 5px 16px;padding:0;'>")
                in_ol = True
            out.append(f"<li style='margin:3px 0;color:#33302c;'>{fmt(_RE_OL.sub('', line))}</li>")
        else:
            if in_ul: out.append("</ul>"); in_ul = False
            if in_ol: out.append("</ol>"); in_ol = False
            out.append(f"<p style='margin:3px 0;color:#33302c;'>{fmt(line)}</p>")

    if in_ul: out.append("</ul>")
    if in_ol: out.append("</ol>")
    return "".join(out)

def render_rag_html(pdf_ctx):
    if not pdf_ctx or not str(pdf_ctx).strip():
        return "<span style='color:#5e5952;font-style:italic;font-size:12px;'>Run a scan to view matched excerpts from cybershield_threat_knowledge_base.pdf.</span>"
    parts = [p.strip() for p in str(pdf_ctx).split("\n\n---\n\n") if p.strip()]
    cards = []
    for idx, chunk in enumerate(parts, 1):
        safe_chunk = html.escape(chunk).replace("\n", "<br/>")
        cards.append(
            f"<div class='rag-chunk-card'>"
            f"<div style='font-size:10px;font-weight:700;letter-spacing:0.6px;color:#056045;text-transform:uppercase;margin-bottom:3px;'>Matched PDF Excerpt #{idx}</div>"
            f"<div style='color:#33302c;font-size:12px;line-height:1.45;overflow-wrap:anywhere;'>{safe_chunk}</div>"
            f"</div>"
        )
    return "".join(cards)

# ---------------------------------------------------------
# 4. Exact Approved Phone & High-Contrast Laptop UI
# ---------------------------------------------------------
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
<meta name="color-scheme" content="light only" />
<title>CyberShield AI — Threat Intelligence</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
<style>
  *, *::before, *::after { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: #f7f3eb;
    color: #1e2220;
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    overflow-x: hidden;
    -webkit-font-smoothing: antialiased;
  }

  .app-shell {
    max-width: 1240px;
    width: 100%;
    margin: 0 auto;
    padding: 10px 20px 14px 20px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  /* Header Card — Rich Warm Beige Swirl on Laptop */
  .hero-banner {
    width: 100%;
    border-radius: 14px;
    border: 1.5px solid #c2ae91;
    padding: 10px 22px;
    text-align: center;
    box-shadow: 0 3px 10px rgba(68, 52, 30, 0.08);
    background:
      radial-gradient(ellipse 68% 80% at 50% 50%, rgba(196, 169, 134, 0.55) 0%, rgba(231, 218, 197, 0) 72%),
      repeating-radial-gradient(circle at 50% 60%, rgba(155, 126, 88, 0.28) 0px, rgba(155, 126, 88, 0.28) 18px, transparent 18px, transparent 46px),
      #e7dac5;
  }
  .hero-row {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
  }
  .hero-brand {
    display: inline-flex;
    align-items: center;
    gap: 7px;
  }
  .hero-title {
    color: #1e2220;
    font-size: 20px;
    font-weight: 600;
    letter-spacing: -0.4px;
  }
  .hero-sub-desktop {
    color: #4a453e;
    font-size: 13px;
    max-width: 780px;
    margin: 3px auto 0 auto;
    line-height: 1.38;
  }
  .hero-mobile-pill { display: none; }

  /* White Input Console */
  .island-console {
    width: 100%;
    background: #ffffff;
    border: 1.5px solid #c6b59c;
    border-radius: 14px;
    padding: 10px 12px;
    box-shadow: 0 6px 18px rgba(60, 46, 28, 0.08);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .island-console textarea {
    width: 100%;
    resize: none;
    background: #faf7f1;
    color: #1e2220;
    border: 1.5px solid #cbbba4;
    border-radius: 10px;
    font-family: inherit;
    font-size: 14px;
    padding: 9px 12px;
    line-height: 1.4;
    outline: none;
    min-height: 62px;
  }
  .island-console textarea:focus {
    background: #ffffff;
    border-color: #056045;
    box-shadow: 0 0 0 3px rgba(5, 96, 69, 0.18);
  }
  .island-console textarea::placeholder { color: #7e786f; }

  .btn-row {
    display: flex;
    flex-direction: row;
    gap: 8px;
    width: 100%;
  }
  .btn-green {
    flex: 3 1 0%;
    height: 38px;
    background: #056045;
    color: #ffffff;
    border: 1px solid #056045;
    border-radius: 9px;
    font-family: inherit;
    font-weight: 600;
    font-size: 13.5px;
    cursor: pointer;
    transition: background 0.15s ease;
  }
  .btn-green:hover:not(:disabled) { background: #044d37; }
  .btn-green:disabled { background: #2f7a63; border-color: #2f7a63; cursor: wait; opacity: 0.92; }

  .btn-outline {
    flex: 1 1 0%;
    min-width: 72px;
    height: 38px;
    background: #ffffff;
    color: #1e2220;
    border: 1.5px solid #bfa98d;
    border-radius: 9px;
    font-family: inherit;
    font-weight: 500;
    font-size: 13.5px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .btn-outline:hover { background: #efe6d8; border-color: #056045; color: #056045; }

  /* Status / Verdict Bar */
  .status-bar {
    width: 100%;
    border-radius: 12px;
    padding: 9px 14px;
    box-shadow: 0 3px 10px rgba(68, 52, 30, 0.07);
  }
  .status-top {
    display: flex;
    align-items: center;
    gap: 10px;
    width: 100%;
  }
  .status-tag-wrap {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    flex-shrink: 0;
  }
  .status-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .status-tag { font-size: 10.5px; font-weight: 700; letter-spacing: 0.7px; text-transform: uppercase; }
  .status-sep { color: #b8a489; }
  .status-msg-desktop { flex: 1 1 auto; min-width: 0; }
  .status-msg-mobile { display: none; }
  .status-title { font-size: 13.5px; font-weight: 600; }
  .status-sub { font-size: 12.5px; }
  .status-title-m { font-size: 13px; font-weight: 600; }
  .status-sub-m { font-size: 12px; }
  .status-badge {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.6px;
    padding: 4px 11px;
    border-radius: 6px;
    flex-shrink: 0;
    margin-left: auto;
    white-space: nowrap;
    color: #ffffff;
  }

  @keyframes cs-spin { to { transform: rotate(360deg); } }
  .cs-spinner {
    width: 13px;
    height: 13px;
    border: 2px solid #8ec9b0;
    border-top-color: #056045;
    border-radius: 50%;
    animation: cs-spin 0.7s linear infinite;
    flex-shrink: 0;
    display: inline-block;
  }

  .status-idle { background: #e6d9c3; border: 1.5px solid #c2ae91; }
  .status-idle .status-dot { background: #056045; box-shadow: 0 0 0 3px #bdd5cb; }
  .status-idle .status-tag { color: #056045; }
  .status-idle .status-title, .status-idle .status-title-m { color: #1e2220; }
  .status-idle .status-sub, .status-idle .status-sub-m { color: #4d4841; }
  .status-idle .status-badge { background: #056045; }

  .status-scam { background: #fbd5d2; border: 1.5px solid #de7f78; }
  .status-scam .status-dot { background: #b91c1c; box-shadow: 0 0 0 3px #f2b4af; }
  .status-scam .status-tag { color: #b91c1c; }
  .status-scam .status-title, .status-scam .status-title-m { color: #7f1d1d; }
  .status-scam .status-sub, .status-scam .status-sub-m { color: #991b1b; }
  .status-scam .status-badge { background: #b91c1c; }

  .status-warn { background: #fce4b4; border: 1.5px solid #d9a042; }
  .status-warn .status-dot { background: #b45309; box-shadow: 0 0 0 3px #f0c97d; }
  .status-warn .status-tag { color: #b45309; }
  .status-warn .status-title, .status-warn .status-title-m { color: #78350f; }
  .status-warn .status-sub, .status-warn .status-sub-m { color: #92400e; }
  .status-warn .status-badge { background: #b45309; }

  .status-safe { background: #d4eee1; border: 1.5px solid #6cb596; }
  .status-safe .status-dot { background: #056045; box-shadow: 0 0 0 3px #a4d9c2; }
  .status-safe .status-tag { color: #056045; }
  .status-safe .status-title, .status-safe .status-title-m { color: #054733; }
  .status-safe .status-sub, .status-safe .status-sub-m { color: #195642; }
  .status-safe .status-badge { background: #056045; }

  .status-scanning { background: #d8efe5; border: 1.5px solid #75bba0; }
  .status-scanning .status-tag { color: #056045; }
  .status-scanning .status-title, .status-scanning .status-title-m { color: #054733; }
  .status-scanning .status-sub, .status-scanning .status-sub-m { color: #1e5945; }
  .status-scanning .status-badge { background: #056045; }

  /* Agents Section — Desktop: 3 Rich Sand Columns */
  .cs-seg-bar { display: none; }
  .agents-deck {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    width: 100%;
  }
  .agent-sand-card {
    background: #e6d9c3;
    border: 1.5px solid #c2ae91;
    border-radius: 14px;
    padding: 12px 14px;
    box-shadow: 0 3px 10px rgba(68, 52, 30, 0.08);
    height: calc(100vh - 375px);
    min-height: 195px;
    max-height: 330px;
    display: flex;
    flex-direction: column;
    text-align: left;
    min-width: 0;
  }
  .agent-card-head {
    display: flex;
    align-items: center;
    gap: 9px;
    padding-bottom: 8px;
    margin-bottom: 8px;
    border-bottom: 1px solid #c9b69a;
    flex: 0 0 auto;
  }
  .agent-icon-circle {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: #d5c3a7;
    border: 1px solid #bda787;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .agent-title { color: #1e2220; font-size: 13.5px; font-weight: 600; line-height: 1.2; }
  .agent-model {
    color: #5e5952;
    font-size: 10.5px;
    font-family: ui-monospace, SFMono-Regular, monospace;
    margin-top: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .agent-sand-body {
    flex: 1 1 auto;
    overflow-y: auto;
    padding-right: 4px;
    font-size: 13px;
    line-height: 1.48;
    color: #33302c;
    overflow-wrap: anywhere;
    word-break: break-word;
  }
  .agent-sand-body::-webkit-scrollbar, .rag-clean-box::-webkit-scrollbar { width: 4px; }
  .agent-sand-body::-webkit-scrollbar-thumb, .rag-clean-box::-webkit-scrollbar-thumb { background: #b5a184; border-radius: 999px; }

  /* Capabilities Strip */
  .cap-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
    width: 100%;
  }
  .cap-card {
    background: #e6d9c3;
    border: 1.5px solid #c2ae91;
    border-radius: 10px;
    padding: 8px 11px;
    box-shadow: 0 2px 8px rgba(68, 52, 30, 0.07);
    display: flex;
    align-items: center;
    gap: 9px;
    min-width: 0;
  }
  .cap-icon-circle {
    width: 26px;
    height: 26px;
    border-radius: 50%;
    background: #d5c3a7;
    border: 1px solid #bda787;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
  }

  /* RAG Accordion */
  details.island-rag-mini {
    width: 100%;
    background: #e6d9c3;
    border: 1.5px solid #c2ae91;
    border-radius: 10px;
    padding: 7px 12px;
    box-shadow: 0 2px 8px rgba(68, 52, 30, 0.07);
  }
  details.island-rag-mini summary {
    list-style: none;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    color: #1e2220;
    font-weight: 600;
    font-size: 12.5px;
    user-select: none;
  }
  details.island-rag-mini summary::-webkit-details-marker { display: none; }
  .rag-arrow {
    color: #056045;
    font-size: 11px;
    transition: transform 0.18s ease;
    flex-shrink: 0;
  }
  details.island-rag-mini[open] .rag-arrow { transform: rotate(-90deg); }
  .rag-clean-box {
    background: #f7f3eb;
    border: 1px solid #c2ae91;
    border-radius: 9px;
    padding: 9px;
    max-height: 200px;
    overflow-y: auto;
    margin-top: 8px;
  }
  .rag-chunk-card {
    background: #ffffff;
    border: 1px solid #c9b69a;
    border-radius: 9px;
    padding: 9px 11px;
    margin-bottom: 7px;
  }
  .rag-chunk-card:last-child { margin-bottom: 0; }

  /* ================= MOBILE FULL-WIDTH NATIVE APP (<= 900px) ================= */
  @media (max-width: 900px) {
    html, body { background: #f8f6f2; }
    .app-shell { padding: 8px 10px 18px 10px; gap: 8px; }

    .hero-banner {
      border: 1px solid #ebe4da;
      box-shadow: none;
      padding: 10px 13px;
      border-radius: 12px;
      text-align: left;
      background:
        radial-gradient(ellipse 65% 70% at 50% 50%, rgba(235,221,206,0.78) 0%, rgba(248,246,242,0) 70%),
        repeating-radial-gradient(circle at 50% 60%, rgba(214,196,177,0.16) 0px, rgba(214,196,177,0.16) 18px, transparent 18px, transparent 48px),
        #f9f6f1;
    }
    .hero-row { display: flex; align-items: center; justify-content: space-between; width: 100%; }
    .hero-title { font-size: 17px; }
    .hero-sub-desktop { display: none; }
    .hero-mobile-pill {
      display: inline-flex;
      align-items: center;
      font-size: 10px;
      font-weight: 700;
      color: #056045;
      background: #e5efe9;
      border: 1px solid #cde2d6;
      padding: 3px 9px;
      border-radius: 999px;
      letter-spacing: 0.4px;
      flex-shrink: 0;
    }

    .island-console {
      border: 1px solid #e6dfd5;
      box-shadow: 0 5px 16px rgba(45, 38, 28, 0.04);
      padding: 10px;
      border-radius: 13px;
    }
    .island-console textarea {
      background: #faf8f5;
      border: 1px solid #dfd7cb;
      font-size: 15px;
      padding: 9px 11px;
      min-height: 58px;
    }
    .btn-green, .btn-outline { height: 42px; font-size: 13.5px; }
    .btn-outline { border: 1px solid #d5cdc1; }

    .status-bar { padding: 10px 12px; border-radius: 12px; box-shadow: none; }
    .status-idle { background: #f3ede4; border: 1px solid #e2d9cd; }
    .status-scam { background: #fdf0ef; border: 1px solid #f5c2be; }
    .status-warn { background: #fef7e8; border: 1px solid #f3d7a0; }
    .status-safe { background: #eaf5f0; border: 1px solid #b7dfd0; }
    .status-scanning { background: #edf5f1; border: 1px solid #b9dacb; }
    .status-sep, .status-msg-desktop { display: none; }
    .status-msg-mobile { display: block; margin-top: 5px; line-height: 1.35; }

    .cs-seg-bar {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 4px;
      background: #eae2d6;
      border: 1px solid #dfd5c7;
      border-radius: 11px;
      padding: 3px;
      width: 100%;
    }
    .cs-seg-btn {
      display: flex;
      align-items: center;
      justify-content: center;
      height: 36px;
      border: none;
      border-radius: 8px;
      font-family: inherit;
      font-size: 12.5px;
      font-weight: 600;
      color: #4f4b44;
      background: transparent;
      cursor: pointer;
      user-select: none;
      -webkit-tap-highlight-color: transparent;
      transition: all 0.15s ease;
      white-space: nowrap;
    }
    .cs-seg-btn.active {
      background: #056045;
      color: #ffffff;
      box-shadow: 0 2px 6px rgba(5, 96, 69, 0.25);
    }

    .agents-deck { display: block; width: 100%; }
    .agent-sand-card {
      display: none;
      background: #f3ede4;
      border: 1px solid #e7dfd4;
      box-shadow: none;
      width: 100%;
      height: auto;
      min-height: 165px;
      max-height: 320px;
      padding: 12px 13px;
      border-radius: 13px;
    }
    .agent-sand-card.active-card { display: flex; }
    .agent-card-head { border-bottom-color: #e4dcd1; }
    .agent-icon-circle, .cap-icon-circle { background: #ebe4d9; border: none; }
    .agent-sand-body { font-size: 13px; line-height: 1.5; }

    .cap-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 7px; }
    .cap-card {
      background: #f3ede4;
      border: 1px solid #e7dfd4;
      box-shadow: none;
      padding: 8px 10px;
      gap: 8px;
      border-radius: 10px;
    }
    .cap-sub { display: none; }

    details.island-rag-mini {
      background: #f3ede4;
      border: 1px solid #e4dcd1;
      box-shadow: none;
      padding: 9px 12px;
      border-radius: 11px;
    }
    .rag-clean-box { background: #faf8f5; border-color: #e4dcd1; }
  }
</style>
</head>
<body>
<div class="app-shell">
  <div class="hero-banner">
    <div class="hero-row">
      <div class="hero-brand">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
          <circle cx="12" cy="12" r="10" fill="#056045"/>
          <path d="M5.5 10.5C8 9.2 10.5 9.2 12 10.5C13.5 11.8 16 11.8 18.5 10.5" stroke="#6ee7b7" stroke-width="1.8" stroke-linecap="round"/>
          <path d="M6 14C8.2 12.7 10.5 12.7 12 14C13.5 15.3 15.8 15.3 18 14" stroke="#d1fae5" stroke-width="1.8" stroke-linecap="round"/>
        </svg>
        <span class="hero-title">CyberShield AI</span>
      </div>
      <span class="hero-mobile-pill">EN · HI · TE</span>
    </div>
    <div class="hero-sub-desktop">
      An intelligent multi-agent AI shield that instantly verifies <strong style="color:#1e2220;">SMS, WhatsApp messages, emails, and links</strong> across English, Hindi, and Telugu — powered by Groq LLMs and live Threat Intelligence RAG.
    </div>
  </div>

  <div class="island-console">
    <textarea id="msgInput" rows="2" placeholder="Paste SMS, WhatsApp message, email, or link..."></textarea>
    <div class="btn-row">
      <button id="scanBtn" class="btn-green" type="button">Check Message</button>
      <button id="clearBtn" class="btn-outline" type="button">Clear</button>
    </div>
  </div>

  <div id="statusBar" class="status-bar status-idle">
    <div class="status-top">
      <div class="status-tag-wrap">
        <span id="statusIndicator" class="status-dot"></span>
        <span id="statusTag" class="status-tag">AI PROTECTION ACTIVE</span>
      </div>
      <span class="status-sep">|</span>
      <div class="status-msg-desktop">
        <span id="statusTitleD" class="status-title">Ready to inspect</span>
        <span id="statusSubD" class="status-sub"> — 3 Groq AI agents & Threat PDF connected.</span>
      </div>
      <span id="statusBadge" class="status-badge">READY</span>
    </div>
    <div class="status-msg-mobile">
      <span id="statusTitleM" class="status-title-m">Ready to inspect:</span>
      <span id="statusSubM" class="status-sub-m"> 3 Groq AI agents & Threat PDF connected.</span>
    </div>
  </div>

  <div class="cs-seg-bar" role="tablist">
    <button class="cs-seg-btn active" type="button" data-tab="1">1 · Scanner</button>
    <button class="cs-seg-btn" type="button" data-tab="2">2 · Analyst</button>
    <button class="cs-seg-btn" type="button" data-tab="3">3 · Advisor</button>
  </div>

  <div class="agents-deck">
    <div id="card1" class="agent-sand-card active-card">
      <div class="agent-card-head">
        <div class="agent-icon-circle">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/><circle cx="11" cy="11" r="3"/></svg>
        </div>
        <div style="min-width:0;flex:1;">
          <div class="agent-title">Agent 1 · Scanner</div>
          <div id="model1" class="agent-model">__FAST_MODEL__</div>
        </div>
      </div>
      <div id="body1" class="agent-sand-body"><p style="margin:0;color:#57524b;font-style:italic;">Paste any SMS, WhatsApp message, email, or link above and tap <strong style="color:#1b1f1d;">Check Message</strong> to see live AI analysis.</p></div>
    </div>

    <div id="card2" class="agent-sand-card">
      <div class="agent-card-head">
        <div class="agent-icon-circle">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>
        </div>
        <div style="min-width:0;flex:1;">
          <div class="agent-title">Agent 2 · Threat Analyst</div>
          <div id="model2" class="agent-model">__SMART_MODEL__</div>
        </div>
      </div>
      <div id="body2" class="agent-sand-body"><p style="margin:0;color:#57524b;font-style:italic;">Paste any SMS, WhatsApp message, email, or link above and tap <strong style="color:#1b1f1d;">Check Message</strong> to see live AI analysis.</p></div>
    </div>

    <div id="card3" class="agent-sand-card">
      <div class="agent-card-head">
        <div class="agent-icon-circle">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3.5V12c0 4.5-3 7.8-7 9-4-1.2-7-4.5-7-9V6.5L12 3z"/><path d="M9.2 12.2l1.9 1.9 3.8-4"/></svg>
        </div>
        <div style="min-width:0;flex:1;">
          <div class="agent-title">Agent 3 · Safety Advisor</div>
          <div id="model3" class="agent-model">__SMART_MODEL__</div>
        </div>
      </div>
      <div id="body3" class="agent-sand-body"><p style="margin:0;color:#57524b;font-style:italic;">Paste any SMS, WhatsApp message, email, or link above and tap <strong style="color:#1b1f1d;">Check Message</strong> to see live AI analysis.</p></div>
    </div>
  </div>

  <div class="cap-grid">
    <div class="cap-card">
      <div class="cap-icon-circle">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 10h18"/></svg>
      </div>
      <div style="min-width:0;">
        <div style="color:#1e2220;font-size:12px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">Banking & UPI</div>
        <div class="cap-sub" style="color:#57524b;font-size:10.5px;">KYC, OTP & collect traps</div>
      </div>
    </div>
    <div class="cap-card">
      <div class="cap-icon-circle">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M2 12h20"/></svg>
      </div>
      <div style="min-width:0;">
        <div style="color:#1e2220;font-size:12px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">Phishing URLs</div>
        <div class="cap-sub" style="color:#57524b;font-size:10.5px;">Lookalike links & APKs</div>
      </div>
    </div>
    <div class="cap-card">
      <div class="cap-icon-circle">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2"><path d="M12 3l7 3.5V12c0 4.5-3 7.8-7 9-4-1.2-7-4.5-7-9V6.5L12 3z"/><path d="M9 12l2 2 4-4"/></svg>
      </div>
      <div style="min-width:0;">
        <div style="color:#1e2220;font-size:12px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">Multilingual RAG</div>
        <div class="cap-sub" style="color:#57524b;font-size:10.5px;">EN · HI · TE (__CHUNK_COUNT__ chunks)</div>
      </div>
    </div>
    <div class="cap-card">
      <div class="cap-icon-circle">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2"><path d="M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8z"/><path d="M5 20a7 7 0 0 1 14 0"/></svg>
      </div>
      <div style="min-width:0;">
        <div style="color:#1e2220;font-size:12px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">Social Scams</div>
        <div class="cap-sub" style="color:#57524b;font-size:10.5px;">Digital arrest & job lures</div>
      </div>
    </div>
  </div>

  <details class="island-rag-mini">
    <summary>
      <span>View Matched Reference from Threat Knowledge PDF (RAG Proof)</span>
      <span class="rag-arrow">◀</span>
    </summary>
    <div id="ragBox" class="rag-clean-box">
      <span style="color:#5e5952;font-style:italic;font-size:12px;">Run a scan to view matched excerpts from cybershield_threat_knowledge_base.pdf.</span>
    </div>
  </details>
</div>

<script>
const IDLE_HTML = '<p style="margin:0;color:#57524b;font-style:italic;">Paste any SMS, WhatsApp message, email, or link above and tap <strong style="color:#1b1f1d;">Check Message</strong> to see live AI analysis.</p>';
const RAG_IDLE  = '<span style="color:#5e5952;font-style:italic;font-size:12px;">Run a scan to view matched excerpts from cybershield_threat_knowledge_base.pdf.</span>';

const msgInput  = document.getElementById('msgInput');
const scanBtn   = document.getElementById('scanBtn');
const clearBtn  = document.getElementById('clearBtn');
const statusBar = document.getElementById('statusBar');
const indicator = document.getElementById('statusIndicator');
const statusTag = document.getElementById('statusTag');
const titleD    = document.getElementById('statusTitleD');
const subD      = document.getElementById('statusSubD');
const titleM    = document.getElementById('statusTitleM');
const subM      = document.getElementById('statusSubM');
const badgeEl   = document.getElementById('statusBadge');
const body1     = document.getElementById('body1');
const body2     = document.getElementById('body2');
const body3     = document.getElementById('body3');
const model1    = document.getElementById('model1');
const model2    = document.getElementById('model2');
const model3    = document.getElementById('model3');
const ragBox    = document.getElementById('ragBox');

function setStatus(kind, tag, title, subtitle, badge, spinning = false) {
  statusBar.className = 'status-bar status-' + kind;
  indicator.className = spinning ? 'cs-spinner' : 'status-dot';
  statusTag.textContent = tag;
  titleD.textContent = title;
  subD.textContent = ' — ' + subtitle;
  titleM.textContent = title + ':';
  subM.textContent = ' ' + subtitle;
  badgeEl.textContent = badge;
}

document.querySelectorAll('.cs-seg-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const idx = btn.getAttribute('data-tab');
    document.querySelectorAll('.cs-seg-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    [1, 2, 3].forEach(n => {
      document.getElementById('card' + n).classList.toggle('active-card', String(n) === idx);
    });
  });
});

async function runScan() {
  const text = (msgInput.value || '').trim();
  if (!text) {
    setStatus('idle', 'INPUT REQUIRED', 'No message entered', 'Paste an SMS, WhatsApp message, email, or link.', 'READY');
    return;
  }

  scanBtn.disabled = true;
  scanBtn.textContent = 'Scanning...';
  setStatus('scanning', 'ANALYZING', 'Scanning message & links', 'Running 3 AI agents & Threat Knowledge PDF...', 'SCANNING', true);
  body1.innerHTML = '<p style="margin:0;color:#57524b;font-style:italic;">Inspecting URLs, urgency triggers, UPI/OTP/KYC lures, and Threat PDF patterns...</p>';
  body2.innerHTML = '<p style="margin:0;color:#57524b;font-style:italic;">Classifying threat category, attacker trick, and 0%–100% risk score...</p>';
  body3.innerHTML = '<p style="margin:0;color:#57524b;font-style:italic;">Preparing final verdict and 3 actionable safety steps...</p>';

  try {
    const res = await fetch('/api/scan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text })
    });
    const data = await res.json();
    if (!res.ok || data.error) {
      throw new Error(data.error || 'Server error while scanning.');
    }

    setStatus(data.kind, data.tag, data.title, data.subtitle, data.badge, false);
    body1.innerHTML = data.a1_html;
    body2.innerHTML = data.a2_html;
    body3.innerHTML = data.a3_html;
    ragBox.innerHTML = data.rag_html;
    if (data.fast_model) model1.textContent = data.fast_model;
    if (data.smart_model) {
      model2.textContent = data.smart_model;
      model3.textContent = data.smart_model;
    }
  } catch (err) {
    const msg = (err && err.message) ? err.message : 'Temporary API issue. Please retry.';
    setStatus('warn', 'SCAN ERROR', 'Could not finish scan', msg, 'ERROR', false);
    const errHtml = '<p style="margin:0;color:#78350f;">' + msg + '</p>';
    body1.innerHTML = errHtml;
    body2.innerHTML = errHtml;
    body3.innerHTML = errHtml;
  } finally {
    scanBtn.disabled = false;
    scanBtn.textContent = 'Check Message';
  }
}

scanBtn.addEventListener('click', runScan);
msgInput.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') runScan();
});
clearBtn.addEventListener('click', () => {
  msgInput.value = '';
  setStatus('idle', 'AI PROTECTION ACTIVE', 'Ready to inspect', '3 Groq AI agents & Threat PDF connected.', 'READY', false);
  body1.innerHTML = IDLE_HTML;
  body2.innerHTML = IDLE_HTML;
  body3.innerHTML = IDLE_HTML;
  ragBox.innerHTML = RAG_IDLE;
  msgInput.focus();
});
</script>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    page = (
        HTML_TEMPLATE
        .replace("__CHUNK_COUNT__", str(CHUNK_COUNT))
        .replace("__FAST_MODEL__", html.escape(_MODEL_CACHE["fast"]))
        .replace("__SMART_MODEL__", html.escape(_MODEL_CACHE["smart"]))
    )
    return page, 200, {"Content-Type": "text/html; charset=utf-8"}

@app.route("/api/scan", methods=["POST"])
def api_scan():
    payload = request.get_json(silent=True) or {}
    user_text = str(payload.get("message", "")).strip()
    if not user_text:
        return jsonify({"error": "Please enter a message or link to scan."}), 400

    try:
        client, fast_model, smart_model = _get_client_and_models()
        pdf_context = retrieve_pdf_context(user_text, k=3)

        scan_out = _call_agent(
            client,
            fast_model,
            ROLE_SCANNER,
            f"USER MESSAGE / LINK:\n{user_text}\n\nRELEVANT PDF THREAT KNOWLEDGE:\n{pdf_context}",
            max_tokens=230,
        )

        shared_prompt = (
            f"USER MESSAGE / LINK:\n{user_text}\n\n"
            f"PDF KNOWLEDGE:\n{pdf_context}\n\n"
            f"SCANNER FINDINGS:\n{scan_out}"
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_analyst = pool.submit(_call_agent, client, smart_model, ROLE_ANALYST, shared_prompt, 260)
            f_advisor = pool.submit(_call_agent, client, smart_model, ROLE_ADVISOR, shared_prompt, 240)
            analysis_out = f_analyst.result()
            advice_out = f_advisor.result()

        first_line = next((l for l in advice_out.splitlines() if l.strip()), "").upper()
        if "FAKE" in first_line or "SCAM" in first_line:
            kind, tag, title, subtitle, badge = (
                "scam", "THREAT DETECTED", "Fake / Scam Detected",
                "Do not click links or share OTPs, UPI PINs, or bank info.", "FAKE / SCAM"
            )
        elif "SUSPICIOUS" in first_line:
            kind, tag, title, subtitle, badge = (
                "warn", "CAUTION ALERT", "Suspicious Content",
                "Verify via an official channel before clicking or replying.", "SUSPICIOUS"
            )
        else:
            kind, tag, title, subtitle, badge = (
                "safe", "SCAN VERIFIED", "Safe / Genuine Message",
                "No phishing or scam indicators detected.", "VERIFIED SAFE"
            )

        return jsonify({
            "kind": kind,
            "tag": tag,
            "title": title,
            "subtitle": subtitle,
            "badge": badge,
            "a1_html": md_to_html(scan_out),
            "a2_html": md_to_html(analysis_out),
            "a3_html": md_to_html(advice_out),
            "rag_html": render_rag_html(pdf_context),
            "fast_model": fast_model,
            "smart_model": smart_model,
        })
    except Exception as exc:
        return jsonify({"error": str(exc)[:180]}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
