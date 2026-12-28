from concurrent.futures import ThreadPoolExecutor
import html
import inspect
import os
import re
import gradio as gr
from groq import Groq
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------
# 1. Secure Groq API Key & Ultra-Fast Dual-Model Routing
# ---------------------------------------------------------
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
if not GROQ_API_KEY or not GROQ_API_KEY.startswith("gsk_"):
    raise ValueError(
        "GROQ_API_KEY missing or invalid! Set GROQ_API_KEY in PowerShell or Hugging Face Secrets."
    )

print("Connecting to Groq and selecting fastest models...", flush=True)
SKIP_KEYWORDS = ("whisper", "tts", "guard", "orpheus", "playai", "embed", "compound", "safeguard", "allam", "vision")
all_models = [
    m.id for m in Groq(api_key=GROQ_API_KEY).models.list().data
    if not any(w in m.id.lower() for w in SKIP_KEYWORDS)
]

llama_models = [m for m in all_models if "llama" in m.lower()]
other_clean  = [m for m in all_models if "llama" not in m.lower() and "qwen" not in m.lower()]
models = (llama_models + other_clean) or all_models

def _pick_model(candidates, regex_patterns):
    for pat in regex_patterns:
        rx = re.compile(pat, flags=re.IGNORECASE)
        for m in candidates:
            if rx.search(m):
                return m
    return None

FAST_MODEL = (
    _pick_model(models, (
        r"llama-3\.1-8b-instant",
        r"8b-instant",
        r"(?:^|[-_/])8b(?:$|[-_/])",
        r"instant",
        r"scout",
        r"(?:^|[-_/])20b(?:$|[-_/])",
    ))
    or models[0]
)
SMART_MODEL = (
    _pick_model(models, (
        r"llama-3\.3-70b-versatile",
        r"70b-versatile",
        r"(?:^|[-_/])70b(?:$|[-_/])",
        r"maverick",
        r"(?:^|[-_/])120b(?:$|[-_/])",
        r"gpt-oss",
    ))
    or (models[1] if len(models) > 1 else models[0])
)

fast_llm = ChatGroq(
    model=FAST_MODEL,
    temperature=0.1,
    max_tokens=230,
    timeout=25,
    max_retries=1,
    api_key=GROQ_API_KEY,
)
smart_llm = ChatGroq(
    model=SMART_MODEL,
    temperature=0.1,
    max_tokens=270,
    timeout=25,
    max_retries=1,
    api_key=GROQ_API_KEY,
)

# ---------------------------------------------------------
# 2. Threat Knowledge PDF Ingestion & Fast BM25 RAG
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "cybershield_threat_knowledge_base.pdf")
if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(f"PDF missing: {PDF_PATH}")

reader = PdfReader(PDF_PATH)
full_pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)

splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
pdf_chunks = splitter.split_text(full_pdf_text)
_chunk_count = len(pdf_chunks)

_RE_WORD   = re.compile(r"\w+")
_RE_THINK  = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_RE_BOLD   = re.compile(r"\*\*(.+?)\*\*")
_RE_ITALIC = re.compile(r"\*(.+?)\*")
_RE_CODE   = re.compile(r"`(.+?)`")
_RE_HEAD   = re.compile(r"^#+\s*")
_RE_UL     = re.compile(r"^[-*•]\s+")
_RE_OL     = re.compile(r"^\d+[.)]\s+")

def tokenize(text):
    return _RE_WORD.findall(text.lower())

bm25 = BM25Okapi([tokenize(c) for c in pdf_chunks])

def retrieve_pdf_context(query, k=3):
    scores = bm25.get_scores(tokenize(query))
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:min(k, len(pdf_chunks))]
    if max(scores) == 0:
        top_indices = list(range(min(2, len(pdf_chunks))))
    return "\n\n---\n\n".join(pdf_chunks[i] for i in top_indices)

# ---------------------------------------------------------
# 3. LangChain LCEL 3-Agent Pipeline (Parallel L2/L3)
# ---------------------------------------------------------
def create_agent(role, llm):
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"You are a {role}. Keep your answer concise, structured, and easy to scan."),
        ("human", "{input}")
    ])
    return prompt | llm | StrOutputParser()

scanner_agent = create_agent(
    "Multilingual Cybersecurity Phishing & URL Inspector (understands English, Hindi/Hinglish, and Telugu/Tenglish). "
    "Use the provided Threat Knowledge Base PDF excerpts AND your own intelligence to inspect the message or URL. "
    "Spot fake domains, urgency/fear tactics, UPI/OTP/KYC traps, or APK malware, or confirm if the message is genuine. "
    "Always respond in clear, professional English using 3 to 4 crisp bullet points",
    fast_llm
)

analyst_agent = create_agent(
    "Cyber Threat & Social Engineering Analyst. Using the PDF Threat Knowledge Base and Scanner findings, "
    "identify the exact Scam/Threat Category, give a Risk Score (0% to 100%), and explain the attacker's hidden trick in 2 short lines. "
    "Always write your entire response in clear, professional English",
    smart_llm
)

advisor_agent = create_agent(
    "Cybersecurity Safety Advisor. Based on the message, PDF threat patterns, and Scanner findings, "
    "your very first line MUST be exactly one of: 'VERDICT: FAKE / SCAM', 'VERDICT: SUSPICIOUS', or 'VERDICT: SAFE'. "
    "Then give 3 short, actionable safety steps for the user. "
    "Always write your entire response in clear, professional English",
    smart_llm
)

def clean_llm_text(text):
    raw = str(text or "")
    cleaned = _RE_THINK.sub("", raw).strip()
    if not cleaned:
        cleaned = raw.replace("<think>", "").replace("</think>", "").strip()
    return cleaned or "No suspicious indicators returned by this agent."

def _parse_verdict_banner(advice_out):
    first_line = next((l for l in advice_out.splitlines() if l.strip()), "").upper()
    if "FAKE" in first_line or "SCAM" in first_line:
        return "SCAM"
    if "SUSPICIOUS" in first_line:
        return "WARN"
    return "SAFE"

# ---------------------------------------------------------
# 4. UI Renderers
# ---------------------------------------------------------
def md_to_html(text):
    if not text:
        return ""
    safe = html.escape(str(text).strip())
    lines = safe.splitlines()
    out, in_ul, in_ol = [], False, False

    def fmt_inline(s):
        s = _RE_BOLD.sub(r"<strong style='color:#1b1f1d;'>\1</strong>", s)
        s = _RE_ITALIC.sub(r"<em>\1</em>", s)
        s = _RE_CODE.sub(
            r"<code style='background:#d8cab3;color:#056045;padding:1px 5px;border-radius:4px;font-size:12px;word-break:break-all;'>\1</code>",
            s
        )
        return s

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            if in_ul: out.append("</ul>"); in_ul = False
            if in_ol: out.append("</ol>"); in_ol = False
            continue
        if line.startswith("#"):
            if in_ul: out.append("</ul>"); in_ul = False
            if in_ol: out.append("</ol>"); in_ol = False
            heading = _RE_HEAD.sub("", line)
            out.append(f"<div style='color:#1b1f1d;font-weight:600;margin:5px 0 2px 0;font-size:13px;'>{fmt_inline(heading)}</div>")
        elif _RE_UL.match(line):
            if in_ol: out.append("</ol>"); in_ol = False
            if not in_ul:
                out.append("<ul style='margin:3px 0 5px 16px;padding:0;list-style-type:disc;'>")
                in_ul = True
            out.append(f"<li style='margin:3px 0;color:#33302c;'>{fmt_inline(_RE_UL.sub('', line))}</li>")
        elif _RE_OL.match(line):
            if in_ul: out.append("</ul>"); in_ul = False
            if not in_ol:
                out.append("<ol style='margin:3px 0 5px 16px;padding:0;'>")
                in_ol = True
            out.append(f"<li style='margin:3px 0;color:#33302c;'>{fmt_inline(_RE_OL.sub('', line))}</li>")
        else:
            if in_ul: out.append("</ul>"); in_ul = False
            if in_ol: out.append("</ol>"); in_ol = False
            out.append(f"<p style='margin:3px 0;color:#33302c;'>{fmt_inline(line)}</p>")

    if in_ul: out.append("</ul>")
    if in_ol: out.append("</ol>")
    return "".join(out)

ICON_SCAN = """<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/><circle cx="11" cy="11" r="3"/></svg>"""
ICON_ANALYST = """<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>"""
ICON_ADVISOR = """<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3.5V12c0 4.5-3 7.8-7 9-4-1.2-7-4.5-7-9V6.5L12 3z"/><path d="M9.2 12.2l1.9 1.9 3.8-4"/></svg>"""

IDLE_TEXT   = "Paste any SMS, WhatsApp message, email, or link above and tap **Check Message** to see live AI analysis."
WAIT_SCAN_1 = "Inspecting URLs, urgency triggers, UPI/OTP/KYC lures, and Threat PDF patterns..."
WAIT_SCAN_2 = "Classifying threat category, attacker trick, and 0%–100% risk score..."
WAIT_SCAN_3 = "Preparing final verdict and 3 actionable safety steps..."

def _single_card(card_cls, icon_svg, title, model_name, body_text, is_idle=False):
    body_html = (
        f"<p style='margin:0;color:#57524b;font-style:italic;'>{md_to_html(body_text)}</p>"
        if is_idle else md_to_html(body_text)
    )
    return f"""
    <div class="agent-sand-card {card_cls}">
        <div class="agent-card-head">
            <div class="agent-icon-circle">{icon_svg}</div>
            <div style="min-width:0; flex:1;">
                <div style="color:#1e2220; font-size:13.5px; font-weight:600; line-height:1.2;">{title}</div>
                <div style="color:#5e5952; font-size:10.5px; font-family:ui-monospace,SFMono-Regular,monospace; margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{html.escape(str(model_name))}</div>
            </div>
        </div>
        <div class="agent-sand-body">{body_html}</div>
    </div>
    """

def render_agents_deck(a1, a2, a3, is_idle_1=False, is_idle_2=False, is_idle_3=False):
    c1 = _single_card("cs-card-1", ICON_SCAN, "Agent 1 · Scanner", FAST_MODEL, a1, is_idle_1)
    c2 = _single_card("cs-card-2", ICON_ANALYST, "Agent 2 · Threat Analyst", SMART_MODEL, a2, is_idle_2)
    c3 = _single_card("cs-card-3", ICON_ADVISOR, "Agent 3 · Safety Advisor", SMART_MODEL, a3, is_idle_3)
    return f"""
    <div class="cs-agents-root">
        <input type="radio" name="cs_ag_tab" id="cs_t1" class="cs-tab-radio" checked />
        <input type="radio" name="cs_ag_tab" id="cs_t2" class="cs-tab-radio" />
        <input type="radio" name="cs_ag_tab" id="cs_t3" class="cs-tab-radio" />

        <div class="cs-seg-bar">
            <label for="cs_t1" class="cs-seg-btn cs-seg-1">1 · Scanner</label>
            <label for="cs_t2" class="cs-seg-btn cs-seg-2">2 · Analyst</label>
            <label for="cs_t3" class="cs-seg-btn cs-seg-3">3 · Advisor</label>
        </div>

        <div class="agents-deck">
            {c1}
            {c2}
            {c3}
        </div>
    </div>
    """

def render_rag_html(pdf_ctx):
    if not pdf_ctx or not str(pdf_ctx).strip():
        return """
        <div class="rag-clean-box">
            <span style="color:#5e5952; font-style:italic; font-size:12px;">
                Run a scan to view matched excerpts from cybershield_threat_knowledge_base.pdf.
            </span>
        </div>
        """
    parts = [p.strip() for p in str(pdf_ctx).split("\n\n---\n\n") if p.strip()]
    cards = []
    for idx, chunk in enumerate(parts, 1):
        safe_chunk = html.escape(chunk).replace("\n", "<br/>")
        cards.append(f"""
        <div class="rag-chunk-card">
            <div style="font-size:10px; font-weight:700; letter-spacing:0.6px; color:#056045; text-transform:uppercase; margin-bottom:3px;">
                Matched PDF Excerpt #{idx}
            </div>
            <div style="color:#33302c; font-size:12px; line-height:1.45; overflow-wrap:anywhere;">{safe_chunk}</div>
        </div>
        """)
    return f"<div class='rag-clean-box'>{''.join(cards)}</div>"

def make_status_bar(kind, tag, title, subtitle):
    meta = {
        "IDLE": ("status-idle", "READY"),
        "SCAM": ("status-scam", "FAKE / SCAM"),
        "WARN": ("status-warn", "SUSPICIOUS"),
        "SAFE": ("status-safe", "VERIFIED SAFE"),
    }
    cls, badge = meta[kind]
    return f"""
    <div class="status-bar {cls}">
        <div class="status-top">
            <div class="status-tag-wrap">
                <span class="status-dot"></span>
                <span class="status-tag">{tag}</span>
            </div>
            <span class="status-sep">|</span>
            <div class="status-msg-desktop">
                <span class="status-title">{title}</span>
                <span class="status-sub"> — {subtitle}</span>
            </div>
            <span class="status-badge">{badge}</span>
        </div>
        <div class="status-msg-mobile">
            <span class="status-title-m">{title}:</span>
            <span class="status-sub-m"> {subtitle}</span>
        </div>
    </div>
    """

def make_scanning_bar(sub_desktop="Running 3 AI agents and Threat Knowledge PDF...", sub_mobile="Running 3 AI agents & Threat PDF..."):
    return f"""
    <div class="status-bar status-scanning">
        <div class="status-top">
            <div class="status-tag-wrap">
                <span class="cs-spinner"></span>
                <span class="status-tag">ANALYZING</span>
            </div>
            <span class="status-sep">|</span>
            <div class="status-msg-desktop">
                <span class="status-title">Scanning message & links</span>
                <span class="status-sub"> — {sub_desktop}</span>
            </div>
            <span class="status-badge">SCANNING</span>
        </div>
        <div class="status-msg-mobile">
            <span class="status-title-m">Scanning:</span>
            <span class="status-sub-m"> {sub_mobile}</span>
        </div>
    </div>
    """

def ui_scan(user_text):
    if not user_text or not user_text.strip():
        yield (
            gr.update(value="Check Message", interactive=True),
            make_status_bar("IDLE", "INPUT REQUIRED", "No message entered", "Paste an SMS, WhatsApp message, email, or link."),
            render_agents_deck(IDLE_TEXT, IDLE_TEXT, IDLE_TEXT, True, True, True),
            render_rag_html("")
        )
        return

    pdf_context = retrieve_pdf_context(user_text, k=3)
    rag_html = render_rag_html(pdf_context)

    yield (
        gr.update(value="Scanning...", interactive=False),
        make_scanning_bar(),
        render_agents_deck(WAIT_SCAN_1, WAIT_SCAN_2, WAIT_SCAN_3, True, True, True),
        rag_html
    )

    try:
        scan_out = clean_llm_text(scanner_agent.invoke({
            "input": f"USER MESSAGE / LINK:\n{user_text}\n\nRELEVANT PDF THREAT KNOWLEDGE:\n{pdf_context}"
        }))

        yield (
            gr.update(value="Finalizing...", interactive=False),
            make_scanning_bar(
                "Scanner done — running Threat Analyst & Safety Advisor in parallel...",
                "Scanner done — finishing Analyst & Advisor..."
            ),
            render_agents_deck(scan_out, WAIT_SCAN_2, WAIT_SCAN_3, False, True, True),
            rag_html
        )

        shared_payload = (
            f"USER MESSAGE / LINK:\n{user_text}\n\n"
            f"PDF KNOWLEDGE:\n{pdf_context}\n\n"
            f"SCANNER FINDINGS:\n{scan_out}"
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_analyst = pool.submit(analyst_agent.invoke, {"input": shared_payload})
            f_advisor = pool.submit(advisor_agent.invoke, {"input": shared_payload})
            analysis_out = clean_llm_text(f_analyst.result())
            advice_out   = clean_llm_text(f_advisor.result())

        verdict = _parse_verdict_banner(advice_out)
        if verdict == "SCAM":
            bar = make_status_bar("SCAM", "THREAT DETECTED", "Fake / Scam Detected", "Do not click links or share OTPs, UPI PINs, or bank info.")
        elif verdict == "WARN":
            bar = make_status_bar("WARN", "CAUTION ALERT", "Suspicious Content", "Verify via an official channel before clicking or replying.")
        else:
            bar = make_status_bar("SAFE", "SCAN VERIFIED", "Safe / Genuine Message", "No phishing or scam indicators detected.")

        yield (
            gr.update(value="Check Message", interactive=True),
            bar,
            render_agents_deck(scan_out, analysis_out, advice_out, False, False, False),
            rag_html
        )
    except Exception as exc:
        err_detail = html.escape(str(exc)[:140])
        err_card = f"Scan could not complete: {err_detail}. Please retry in a few seconds."
        yield (
            gr.update(value="Check Message", interactive=True),
            make_status_bar("WARN", "SCAN ERROR", "Temporary API issue", err_detail),
            render_agents_deck(err_card, err_card, err_card, True, True, True),
            rag_html
        )

def ui_clear():
    return (
        "",
        gr.update(value="Check Message", interactive=True),
        make_status_bar("IDLE", "AI PROTECTION ACTIVE", "Ready to inspect", "3 Groq AI agents & Threat PDF connected."),
        render_agents_deck(IDLE_TEXT, IDLE_TEXT, IDLE_TEXT, True, True, True),
        render_rag_html("")
    )

# ---------------------------------------------------------
# 5. High-Contrast Laptop Palette + Exact Approved Mobile UI
# ---------------------------------------------------------
def _build_locked_theme():
    base = gr.themes.Base()
    tokens = {
        "body_background_fill": "#f7f3eb",
        "body_background_fill_dark": "#f7f3eb",
        "body_text_color": "#1e2220",
        "body_text_color_dark": "#1e2220",
        "body_text_color_subdued": "#57524b",
        "body_text_color_subdued_dark": "#57524b",
        "background_fill_primary": "#ffffff",
        "background_fill_primary_dark": "#ffffff",
        "background_fill_secondary": "#e6d9c3",
        "background_fill_secondary_dark": "#e6d9c3",
        "block_background_fill": "transparent",
        "block_background_fill_dark": "transparent",
        "block_border_color": "#c2ae91",
        "block_border_color_dark": "#c2ae91",
        "border_color_primary": "#c2ae91",
        "border_color_primary_dark": "#c2ae91",
        "input_background_fill": "#faf7f1",
        "input_background_fill_dark": "#faf7f1",
        "input_border_color": "#c6b59c",
        "input_border_color_dark": "#c6b59c",
        "button_primary_background_fill": "#056045",
        "button_primary_background_fill_dark": "#056045",
        "button_primary_background_fill_hover": "#044d37",
        "button_primary_background_fill_hover_dark": "#044d37",
        "button_primary_border_color": "#056045",
        "button_primary_border_color_dark": "#056045",
        "button_primary_text_color": "#ffffff",
        "button_primary_text_color_dark": "#ffffff",
        "button_secondary_background_fill": "#ffffff",
        "button_secondary_background_fill_dark": "#ffffff",
        "button_secondary_background_fill_hover": "#efe6d8",
        "button_secondary_background_fill_hover_dark": "#efe6d8",
        "button_secondary_border_color": "#bfa98d",
        "button_secondary_border_color_dark": "#bfa98d",
        "button_secondary_text_color": "#1e2220",
        "button_secondary_text_color_dark": "#1e2220",
        "shadow_drop": "none",
        "shadow_drop_lg": "none",
    }
    valid = inspect.signature(base.set).parameters
    return base.set(**{k: v for k, v in tokens.items() if k in valid})

CUSTOM_THEME = _build_locked_theme()

HEAD_META = """
<meta name="color-scheme" content="light only">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
"""

FORCE_LIGHT_JS = """
() => {
    const lockLight = () => {
        const bg = window.innerWidth <= 900 ? '#f8f6f2' : '#f7f3eb';
        const nodes = [document.documentElement, document.body, document.querySelector('gradio-app')];
        for (const el of nodes) {
            if (!el) continue;
            if (el.classList.contains('dark')) el.classList.remove('dark');
            el.style.colorScheme = 'light';
            el.style.backgroundColor = bg;
        }
    };
    lockLight();
    window.addEventListener('resize', lockLight);
    const obs = new MutationObserver(lockLight);
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ['class', 'style'] });
    if (document.body) {
        obs.observe(document.body, { attributes: true, attributeFilter: ['class', 'style'] });
    }
}
"""

responsive_island_css = """
:root, html, html.dark, body, body.dark, gradio-app, gradio-app.dark, .gradio-container, .dark, .dark .gradio-container {
    color-scheme: light !important;
    --body-background-fill: #f7f3eb !important;
    --body-text-color: #1e2220 !important;
    --body-text-color-subdued: #57524b !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #e6d9c3 !important;
    --block-background-fill: transparent !important;
    --block-border-color: #c2ae91 !important;
    --border-color-primary: #c2ae91 !important;
    --input-background-fill: #faf7f1 !important;
    --input-border-color: #c6b59c !important;
    --button-primary-background-fill: #056045 !important;
    --button-primary-background-fill-hover: #044d37 !important;
    --button-primary-border-color: #056045 !important;
    --button-primary-text-color: #ffffff !important;
    --button-secondary-background-fill: #ffffff !important;
    --button-secondary-background-fill-hover: #efe6d8 !important;
    --button-secondary-border-color: #bfa98d !important;
    --button-secondary-text-color: #1e2220 !important;
}

*, *::before, *::after { box-sizing: border-box !important; }

html, body, gradio-app, body.dark, html.dark {
    background: #f7f3eb !important;
    background-color: #f7f3eb !important;
    color: #1e2220 !important;
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow-x: hidden !important;
}

/* Laptop / Desktop Centered Single-Screen Dashboard */
body gradio-app .gradio-container,
body .gradio-container,
.dark .gradio-container,
.gradio-container {
    background: #f7f3eb !important;
    background-color: #f7f3eb !important;
    color: #1e2220 !important;
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    max-width: 1240px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 8px 20px 10px 20px !important;
}
.gradio-container main,
.gradio-container .main,
.gradio-container .app,
.gradio-container .wrap,
.gradio-container .fillable,
.gradio-container .contain {
    padding: 0 !important;
    margin: 0 !important;
    max-width: 100% !important;
    width: 100% !important;
    background: transparent !important;
}
.gradio-container .gap { gap: 7px !important; }

/* Hide Duplicate Gradio Overlays */
[data-testid="status-tracker"],
.eta-bar,
.progress-text,
.progress-level,
.wrap.default.full,
.wrap.default.minimal,
.wrap.minimal {
    display: none !important;
}
.pending, .generating {
    opacity: 1 !important;
    filter: none !important;
    animation: none !important;
}

@keyframes cs-spin {
    to { transform: rotate(360deg); }
}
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

/* Strip Only Gradio's Own Outer HTML Block Chrome */
.cs-flush,
.cs-flush.block,
.cs-flush .html-container,
.cs-flush .prose,
.cs-flush .padding,
.cs-flush .padded,
.cs-flush > .wrap {
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    min-width: 0 !important;
    max-width: 100% !important;
    width: 100% !important;
}

/* Header Card — Rich Warm Beige Swirl Built to Pop on Laptop LCDs */
.hero-banner {
    width: 100% !important;
    border-radius: 14px !important;
    border: 1.5px solid #c2ae91 !important;
    padding: 10px 22px !important;
    text-align: center;
    box-shadow: 0 3px 10px rgba(68, 52, 30, 0.08) !important;
    background:
        radial-gradient(ellipse 68% 80% at 50% 50%, rgba(196, 169, 134, 0.55) 0%, rgba(231, 218, 197, 0) 72%),
        repeating-radial-gradient(circle at 50% 60%, rgba(155, 126, 88, 0.28) 0px, rgba(155, 126, 88, 0.28) 18px, transparent 18px, transparent 46px),
        #e7dac5 !important;
}
.hero-mobile-pill { display: none; }

/* Crisp Pure-White Input Console */
body .gradio-container .island-console,
.dark .gradio-container .island-console,
.island-console {
    width: 100% !important;
    background: #ffffff !important;
    background-color: #ffffff !important;
    border: 1.5px solid #c6b59c !important;
    border-radius: 14px !important;
    padding: 9px 12px !important;
    box-shadow: 0 6px 18px rgba(60, 46, 28, 0.08) !important;
}
.island-console .block,
.island-rag-mini .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    min-width: 0 !important;
}
body .gradio-container .island-console textarea,
.dark .gradio-container .island-console textarea,
.island-console textarea {
    width: 100% !important;
    background: #faf7f1 !important;
    background-color: #faf7f1 !important;
    color: #1e2220 !important;
    border: 1.5px solid #cbbba4 !important;
    border-radius: 10px !important;
    font-size: 14px !important;
    padding: 8px 12px !important;
    line-height: 1.4 !important;
}
body .gradio-container .island-console textarea:focus,
.island-console textarea:focus {
    background: #ffffff !important;
    background-color: #ffffff !important;
    border-color: #056045 !important;
    box-shadow: 0 0 0 3px rgba(5, 96, 69, 0.18) !important;
}
.island-console textarea::placeholder { color: #7e786f !important; }
.island-console label span { display: none !important; }

/* Buttons Always Side-by-Side & Forest Green Locked */
.btn-row {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: 8px !important;
    width: 100% !important;
}
.btn-row > * { min-width: 0 !important; }

body .gradio-container button.island-btn-green,
.dark .gradio-container button.island-btn-green,
.gradio-container .island-btn-green button,
button.island-btn-green,
.gradio-container button.primary {
    background: #056045 !important;
    background-color: #056045 !important;
    color: #ffffff !important;
    border: 1px solid #056045 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: 13.5px !important;
    height: 36px !important;
    min-height: 36px !important;
    flex: 3 1 0% !important;
    min-width: 0 !important;
    width: auto !important;
}
body .gradio-container button.island-btn-green:hover:not(:disabled),
.gradio-container button.primary:hover:not(:disabled) {
    background: #044d37 !important;
    background-color: #044d37 !important;
}
body .gradio-container button.island-btn-green:disabled,
button.island-btn-green:disabled {
    background: #2f7a63 !important;
    background-color: #2f7a63 !important;
    border-color: #2f7a63 !important;
    color: #ffffff !important;
    opacity: 0.92 !important;
    cursor: wait !important;
}

body .gradio-container button.island-btn-outline,
.dark .gradio-container button.island-btn-outline,
.gradio-container .island-btn-outline button,
button.island-btn-outline {
    background: #ffffff !important;
    background-color: #ffffff !important;
    color: #1e2220 !important;
    border: 1.5px solid #bfa98d !important;
    border-radius: 9px !important;
    font-weight: 500 !important;
    font-size: 13.5px !important;
    height: 36px !important;
    min-height: 36px !important;
    flex: 1 1 0% !important;
    min-width: 68px !important;
    width: auto !important;
}
body .gradio-container button.island-btn-outline:hover,
button.island-btn-outline:hover {
    background: #efe6d8 !important;
    background-color: #efe6d8 !important;
    border-color: #056045 !important;
    color: #056045 !important;
}

/* Status / Verdict Bar — Vivid Pastel Fills & Crisp Borders for Laptop */
.status-bar {
    width: 100% !important;
    border-radius: 12px !important;
    padding: 9px 14px !important;
    box-shadow: 0 3px 10px rgba(68, 52, 30, 0.07) !important;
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
.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}
.status-tag {
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.7px;
    text-transform: uppercase;
}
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
    color: #ffffff !important;
}

.status-idle { background: #e6d9c3 !important; border: 1.5px solid #c2ae91 !important; }
.status-idle .status-dot { background: #056045; box-shadow: 0 0 0 3px #bdd5cb; }
.status-idle .status-tag { color: #056045; }
.status-idle .status-title, .status-idle .status-title-m { color: #1e2220; }
.status-idle .status-sub, .status-idle .status-sub-m { color: #4d4841; }
.status-idle .status-badge { background: #056045 !important; }

.status-scam { background: #fbd5d2 !important; border: 1.5px solid #de7f78 !important; }
.status-scam .status-dot { background: #b91c1c; box-shadow: 0 0 0 3px #f2b4af; }
.status-scam .status-tag { color: #b91c1c; }
.status-scam .status-title, .status-scam .status-title-m { color: #7f1d1d; }
.status-scam .status-sub, .status-scam .status-sub-m { color: #991b1b; }
.status-scam .status-badge { background: #b91c1c !important; }

.status-warn { background: #fce4b4 !important; border: 1.5px solid #d9a042 !important; }
.status-warn .status-dot { background: #b45309; box-shadow: 0 0 0 3px #f0c97d; }
.status-warn .status-tag { color: #b45309; }
.status-warn .status-title, .status-warn .status-title-m { color: #78350f; }
.status-warn .status-sub, .status-warn .status-sub-m { color: #92400e; }
.status-warn .status-badge { background: #b45309 !important; }

.status-safe { background: #d4eee1 !important; border: 1.5px solid #6cb596 !important; }
.status-safe .status-dot { background: #056045; box-shadow: 0 0 0 3px #a4d9c2; }
.status-safe .status-tag { color: #056045; }
.status-safe .status-title, .status-safe .status-title-m { color: #054733; }
.status-safe .status-sub, .status-safe .status-sub-m { color: #195642; }
.status-safe .status-badge { background: #056045 !important; }

.status-scanning { background: #d8efe5 !important; border: 1.5px solid #75bba0 !important; }
.status-scanning .status-tag { color: #056045; }
.status-scanning .status-title, .status-scanning .status-title-m { color: #054733; }
.status-scanning .status-sub, .status-scanning .status-sub-m { color: #1e5945; }
.status-scanning .status-badge { background: #056045 !important; }

/* Agents — Laptop: 3 Rich Warm Sand Cards Side-by-Side */
.cs-agents-root {
    position: relative;
    width: 100%;
    max-width: 100%;
}
.cs-tab-radio {
    position: absolute !important;
    opacity: 0 !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    pointer-events: none !important;
}
.cs-seg-bar { display: none !important; }

.agents-deck {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    width: 100%;
}
.agent-sand-card {
    background: #e6d9c3 !important;
    background-color: #e6d9c3 !important;
    border: 1.5px solid #c2ae91 !important;
    border-radius: 14px !important;
    padding: 12px 14px !important;
    box-shadow: 0 3px 10px rgba(68, 52, 30, 0.08) !important;
    height: calc(100vh - 385px);
    min-height: 175px;
    max-height: 300px;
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
    background: #d5c3a7 !important;
    border: 1px solid #bda787 !important;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
}
.agent-sand-body {
    flex: 1 1 auto;
    overflow-y: auto;
    padding-right: 4px;
    font-size: 13px;
    line-height: 1.46;
    color: #33302c !important;
    overflow-wrap: anywhere;
    word-break: break-word;
}
.agent-sand-body::-webkit-scrollbar, .rag-clean-box::-webkit-scrollbar { width: 4px; }
.agent-sand-body::-webkit-scrollbar-thumb, .rag-clean-box::-webkit-scrollbar-thumb { background: #b5a184; border-radius: 999px; }

/* Capabilities Strip — Rich Warm Sand Cards */
.cap-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
    width: 100%;
}
.cap-card {
    background: #e6d9c3 !important;
    background-color: #e6d9c3 !important;
    border: 1.5px solid #c2ae91 !important;
    border-radius: 10px !important;
    padding: 7px 11px !important;
    box-shadow: 0 2px 8px rgba(68, 52, 30, 0.07) !important;
    display: flex;
    align-items: center;
    gap: 9px;
    min-width: 0;
}
.cap-icon-circle {
    width: 26px;
    height: 26px;
    border-radius: 50%;
    background: #d5c3a7 !important;
    border: 1px solid #bda787 !important;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
}

/* RAG Accordion — Rich Warm Sand Bar */
body .gradio-container .island-rag-mini,
.dark .gradio-container .island-rag-mini,
.island-rag-mini {
    width: 100% !important;
    background: #e6d9c3 !important;
    background-color: #e6d9c3 !important;
    border: 1.5px solid #c2ae91 !important;
    border-radius: 10px !important;
    padding: 2px 10px 4px 10px !important;
    box-shadow: 0 2px 8px rgba(68, 52, 30, 0.07) !important;
}
.island-rag-mini > button, .island-rag-mini .label-wrap {
    background: transparent !important;
    padding: 5px 4px !important;
    text-align: left !important;
}
.island-rag-mini .label-wrap span {
    color: #1e2220 !important;
    font-weight: 600 !important;
    font-size: 12px !important;
}
.island-rag-mini svg { color: #056045 !important; stroke: #056045 !important; }
.rag-clean-box {
    background: #f7f3eb !important;
    border: 1px solid #c2ae91 !important;
    border-radius: 10px;
    padding: 9px;
    max-height: 190px;
    overflow-y: auto;
    margin-top: 4px;
}
.rag-chunk-card {
    background: #ffffff !important;
    border: 1px solid #c9b69a !important;
    border-radius: 9px;
    padding: 9px 11px;
    margin-bottom: 7px;
}

/* ================= MOBILE FULL-WIDTH NATIVE APP (<= 900px) — EXACT APPROVED PHONE LOOK ================= */
@media (max-width: 900px) {
    html, body, gradio-app, main, .main, .app, .wrap, .fillable, .contain {
        max-width: 100% !important;
        width: 100% !important;
        margin-left: 0 !important;
        margin-right: 0 !important;
        padding-left: 0 !important;
        padding-right: 0 !important;
        padding-top: 0 !important;
        background: #f8f6f2 !important;
        background-color: #f8f6f2 !important;
    }

    body gradio-app .gradio-container,
    body .gradio-container,
    .dark .gradio-container,
    .gradio-container {
        background: #f8f6f2 !important;
        background-color: #f8f6f2 !important;
        max-width: 100% !important;
        width: 100% !important;
        margin: 0 !important;
        padding: 8px 10px 14px 10px !important;
    }

    .gradio-container > *,
    .gradio-container main,
    .gradio-container .main,
    .gradio-container .app,
    .gradio-container .wrap,
    .gradio-container .fillable,
    .gradio-container .contain,
    .gradio-container .column:not(.island-console),
    .gradio-container .form,
    .gradio-container .gap {
        padding-left: 0 !important;
        padding-right: 0 !important;
        margin-left: 0 !important;
        margin-right: 0 !important;
        max-width: 100% !important;
        width: 100% !important;
    }
    .gradio-container .gap { gap: 8px !important; }

    .hero-banner {
        border: 1px solid #ebe4da !important;
        box-shadow: none !important;
        padding: 10px 13px !important;
        border-radius: 12px !important;
        text-align: left !important;
        background:
            radial-gradient(ellipse 65% 70% at 50% 50%, rgba(235,221,206,0.78) 0%, rgba(248,246,242,0) 70%),
            repeating-radial-gradient(circle at 50% 60%, rgba(214,196,177,0.16) 0px, rgba(214,196,177,0.16) 18px, transparent 18px, transparent 48px),
            #f9f6f1 !important;
    }
    .hero-row {
        display: flex !important;
        align-items: center !important;
        justify-content: space-between !important;
        width: 100% !important;
    }
    .hero-title { font-size: 17px !important; }
    .hero-sub-desktop { display: none !important; }
    .hero-mobile-pill {
        display: inline-flex !important;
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

    body .gradio-container .island-console,
    .island-console {
        border: 1px solid #e6dfd5 !important;
        box-shadow: 0 5px 16px rgba(45, 38, 28, 0.04) !important;
        padding: 10px !important;
        border-radius: 13px !important;
    }
    body .gradio-container .island-console textarea,
    .island-console textarea {
        background: #faf8f5 !important;
        border: 1px solid #dfd7cb !important;
        font-size: 15px !important;
        padding: 9px 11px !important;
        min-height: 54px !important;
    }
    body .gradio-container button.island-btn-green,
    body .gradio-container button.island-btn-outline,
    button.island-btn-green,
    button.island-btn-outline {
        height: 41px !important;
        min-height: 41px !important;
        font-size: 13.5px !important;
    }
    body .gradio-container button.island-btn-outline,
    button.island-btn-outline {
        border: 1px solid #d5cdc1 !important;
    }

    .status-bar { padding: 10px 12px !important; border-radius: 12px !important; box-shadow: none !important; }
    .status-idle { background: #f3ede4 !important; border: 1px solid #e2d9cd !important; }
    .status-scam { background: #fdf0ef !important; border: 1px solid #f5c2be !important; }
    .status-warn { background: #fef7e8 !important; border: 1px solid #f3d7a0 !important; }
    .status-safe { background: #eaf5f0 !important; border: 1px solid #b7dfd0 !important; }
    .status-scanning { background: #edf5f1 !important; border: 1px solid #b9dacb !important; }
    .status-sep, .status-msg-desktop { display: none !important; }
    .status-msg-mobile {
        display: block !important;
        margin-top: 5px;
        line-height: 1.35;
    }

    .cs-seg-bar {
        display: grid !important;
        grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
        gap: 4px !important;
        background: #eae2d6 !important;
        border: 1px solid #dfd5c7 !important;
        border-radius: 11px !important;
        padding: 3px !important;
        margin-bottom: 8px !important;
        width: 100% !important;
    }
    .cs-seg-btn {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        height: 36px !important;
        border-radius: 8px !important;
        font-size: 12.5px !important;
        font-weight: 600 !important;
        color: #4f4b44 !important;
        background: transparent !important;
        cursor: pointer !important;
        margin: 0 !important;
        user-select: none !important;
        -webkit-tap-highlight-color: transparent !important;
        transition: all 0.15s ease !important;
        white-space: nowrap !important;
    }
    #cs_t1:checked ~ .cs-seg-bar .cs-seg-1,
    #cs_t2:checked ~ .cs-seg-bar .cs-seg-2,
    #cs_t3:checked ~ .cs-seg-bar .cs-seg-3 {
        background: #056045 !important;
        color: #ffffff !important;
        box-shadow: 0 2px 6px rgba(5, 96, 69, 0.25) !important;
    }

    .agents-deck { display: block !important; width: 100% !important; }
    .agent-sand-card {
        display: none !important;
        background: #f3ede4 !important;
        border: 1px solid #e7dfd4 !important;
        box-shadow: none !important;
        width: 100% !important;
        height: auto !important;
        min-height: 160px !important;
        max-height: 310px !important;
        padding: 12px 13px !important;
        border-radius: 13px !important;
    }
    .agent-card-head { border-bottom-color: #e4dcd1 !important; }
    .agent-icon-circle, .cap-icon-circle { background: #ebe4d9 !important; border: none !important; }
    #cs_t1:checked ~ .agents-deck .cs-card-1,
    #cs_t2:checked ~ .agents-deck .cs-card-2,
    #cs_t3:checked ~ .agents-deck .cs-card-3 {
        display: flex !important;
    }
    .agent-sand-body { font-size: 13px !important; line-height: 1.5 !important; }

    .cap-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
        gap: 7px !important;
    }
    .cap-card {
        background: #f3ede4 !important;
        border: 1px solid #e7dfd4 !important;
        box-shadow: none !important;
        padding: 8px 10px !important;
        gap: 8px !important;
        border-radius: 10px !important;
    }
    .cap-sub { display: none !important; }

    body .gradio-container .island-rag-mini,
    .island-rag-mini {
        background: #f3ede4 !important;
        border: 1px solid #e4dcd1 !important;
        box-shadow: none !important;
        padding: 4px 10px 6px 10px !important;
        border-radius: 11px !important;
    }
    .rag-clean-box { background: #faf8f5 !important; border-color: #e4dcd1 !important; }
}

footer { display: none !important; }
"""

# ---------------------------------------------------------
# 6. Gradio App Layout & Multi-User Production Launcher
# ---------------------------------------------------------
_blocks_sig = inspect.signature(gr.Blocks.__init__).parameters
_launch_sig = inspect.signature(gr.Blocks.launch).parameters
_is_gr6 = "theme" not in _blocks_sig

_blocks_kwargs = {"title": "CyberShield AI — Threat Intelligence"}
if "fill_width" in _blocks_sig:
    _blocks_kwargs["fill_width"] = True
if not _is_gr6:
    _blocks_kwargs["theme"] = CUSTOM_THEME
    _blocks_kwargs["css"] = responsive_island_css
    if "js" in _blocks_sig:
        _blocks_kwargs["js"] = FORCE_LIGHT_JS
    if "head" in _blocks_sig:
        _blocks_kwargs["head"] = HEAD_META

with gr.Blocks(**_blocks_kwargs) as app:
    gr.HTML("""
    <div class="hero-banner">
        <div class="hero-row" style="display:inline-flex; align-items:center; justify-content:center; gap:8px;">
            <div style="display:inline-flex; align-items:center; gap:7px;">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                    <circle cx="12" cy="12" r="10" fill="#056045"/>
                    <path d="M5.5 10.5C8 9.2 10.5 9.2 12 10.5C13.5 11.8 16 11.8 18.5 10.5" stroke="#6ee7b7" stroke-width="1.8" stroke-linecap="round"/>
                    <path d="M6 14C8.2 12.7 10.5 12.7 12 14C13.5 15.3 15.8 15.3 18 14" stroke="#d1fae5" stroke-width="1.8" stroke-linecap="round"/>
                </svg>
                <span class="hero-title" style="color:#1e2220; font-size:20px; font-weight:600; letter-spacing:-0.4px;">CyberShield AI</span>
            </div>
            <span class="hero-mobile-pill">EN · HI · TE</span>
        </div>
        <div class="hero-sub-desktop" style="color:#4a453e; font-size:13px; max-width:780px; margin:3px auto 0 auto; line-height:1.38;">
            An intelligent multi-agent AI shield that instantly verifies <strong style="color:#1e2220;">SMS, WhatsApp messages, emails, and links</strong> across English, Hindi, and Telugu — powered by Groq LLMs and live Threat Intelligence RAG.
        </div>
    </div>
    """, elem_classes="cs-flush")

    with gr.Column(elem_classes="island-console"):
        msg_input = gr.Textbox(
            show_label=False,
            placeholder="Paste SMS, WhatsApp message, email, or link...",
            lines=2,
            max_lines=3
        )
        with gr.Row(elem_classes="btn-row"):
            scan_btn = gr.Button("Check Message", variant="primary", elem_classes="island-btn-green", scale=3)
            clear_btn = gr.Button("Clear", variant="secondary", elem_classes="island-btn-outline", scale=1)

    verdict_banner = gr.HTML(
        make_status_bar("IDLE", "AI PROTECTION ACTIVE", "Ready to inspect", "3 Groq AI agents & Threat PDF connected."),
        elem_classes="cs-flush"
    )

    agents_deck = gr.HTML(
        render_agents_deck(IDLE_TEXT, IDLE_TEXT, IDLE_TEXT, True, True, True),
        elem_classes="cs-flush"
    )

    gr.HTML(f"""
    <div class="cap-grid">
        <div class="cap-card">
            <div class="cap-icon-circle">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 10h18"/></svg>
            </div>
            <div style="min-width:0;">
                <div style="color:#1e2220; font-size:12px; font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">Banking & UPI</div>
                <div class="cap-sub" style="color:#57524b; font-size:10.5px;">KYC, OTP & collect traps</div>
            </div>
        </div>

        <div class="cap-card">
            <div class="cap-icon-circle">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M2 12h20"/></svg>
            </div>
            <div style="min-width:0;">
                <div style="color:#1e2220; font-size:12px; font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">Phishing URLs</div>
                <div class="cap-sub" style="color:#57524b; font-size:10.5px;">Lookalike links & APKs</div>
            </div>
        </div>

        <div class="cap-card">
            <div class="cap-icon-circle">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2"><path d="M12 3l7 3.5V12c0 4.5-3 7.8-7 9-4-1.2-7-4.5-7-9V6.5L12 3z"/><path d="M9 12l2 2 4-4"/></svg>
            </div>
            <div style="min-width:0;">
                <div style="color:#1e2220; font-size:12px; font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">Multilingual RAG</div>
                <div class="cap-sub" style="color:#57524b; font-size:10.5px;">EN · HI · TE ({_chunk_count} chunks)</div>
            </div>
        </div>

        <div class="cap-card">
            <div class="cap-icon-circle">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="2"><path d="M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8z"/><path d="M5 20a7 7 0 0 1 14 0"/></svg>
            </div>
            <div style="min-width:0;">
                <div style="color:#1e2220; font-size:12px; font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">Social Scams</div>
                <div class="cap-sub" style="color:#57524b; font-size:10.5px;">Digital arrest & job lures</div>
            </div>
        </div>
    </div>
    """, elem_classes="cs-flush")

    with gr.Accordion("View Matched Reference from Threat Knowledge PDF (RAG Proof)", open=False, elem_classes="island-rag-mini"):
        rag_box = gr.HTML(render_rag_html(""), elem_classes="cs-flush")

    _click_sig = inspect.signature(scan_btn.click).parameters
    _scan_evt_kwargs = {"show_progress": "hidden"}
    if "concurrency_limit" in _click_sig:
        _scan_evt_kwargs["concurrency_limit"] = 10

    scan_btn.click(
        fn=ui_scan,
        inputs=[msg_input],
        outputs=[scan_btn, verdict_banner, agents_deck, rag_box],
        **_scan_evt_kwargs
    )
    clear_btn.click(
        fn=ui_clear,
        inputs=[],
        outputs=[msg_input, scan_btn, verdict_banner, agents_deck, rag_box],
        show_progress="hidden"
    )

def launch_app(share=False):
    kwargs = {"share": share}
    if _is_gr6:
        if "theme" in _launch_sig:
            kwargs["theme"] = CUSTOM_THEME
        if "css" in _launch_sig:
            kwargs["css"] = responsive_island_css
        if "js" in _launch_sig:
            kwargs["js"] = FORCE_LIGHT_JS
        if "head" in _launch_sig:
            kwargs["head"] = HEAD_META
    app.launch(**kwargs)

if __name__ == "__main__":
    print(f"Ready! Fast: {FAST_MODEL} | Smart: {SMART_MODEL} | PDF chunks: {_chunk_count}", flush=True)
    launch_app(share=False)