import html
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

# 1. Secure Groq API Key & Dual-Model Setup
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
if not GROQ_API_KEY or not GROQ_API_KEY.startswith("gsk_"):
    raise ValueError(
        "GROQ_API_KEY missing or invalid! Set GROQ_API_KEY in environment or Hugging Face Secrets."
    )

skip = ("whisper", "tts", "guard", "orpheus", "playai", "embed", "compound", "safeguard", "allam")
all_models = [
    m.id for m in Groq(api_key=GROQ_API_KEY).models.list().data
    if not any(w in m.id.lower() for w in skip)
]

llama_models = [m for m in all_models if "llama" in m.lower()]
other_clean  = [m for m in all_models if "llama" not in m.lower() and "qwen" not in m.lower()]
models = (llama_models + other_clean) or all_models

fast_pick  = [m for m in models if any(k in m.lower() for k in ("8b", "instant"))]
smart_pick = [m for m in models if any(k in m.lower() for k in ("70b", "120b", "gpt-oss"))]

FAST_MODEL  = fast_pick[0] if fast_pick else models[0]
SMART_MODEL = smart_pick[0] if smart_pick else (models[1] if len(models) > 1 else models[0])

fast_llm  = ChatGroq(model=FAST_MODEL, temperature=0.1, api_key=GROQ_API_KEY)
smart_llm = ChatGroq(model=SMART_MODEL, temperature=0.1, api_key=GROQ_API_KEY)

# 2. Threat Knowledge PDF Ingestion & BM25 RAG Retriever
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "cybershield_threat_knowledge_base.pdf")
if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(f"PDF missing: {PDF_PATH}")

reader = PdfReader(PDF_PATH)
full_pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)

splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
pdf_chunks = splitter.split_text(full_pdf_text)
_chunk_count = len(pdf_chunks)

def tokenize(text):
    return re.findall(r"\w+", text.lower())

bm25 = BM25Okapi([tokenize(c) for c in pdf_chunks])

def retrieve_pdf_context(query, k=3):
    scores = bm25.get_scores(tokenize(query))
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:min(k, len(pdf_chunks))]
    if max(scores) == 0:
        top_indices = list(range(min(2, len(pdf_chunks))))
    return "\n\n---\n\n".join(pdf_chunks[i] for i in top_indices)

# 3. LangChain LCEL Multi-Agent Pipeline
def create_agent(role, llm):
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"You are a {role}. Keep your answer short, structured, and clear."),
        ("human", "{input}")
    ])
    return prompt | llm | StrOutputParser()

scanner_agent = create_agent(
    "Multilingual Cybersecurity Phishing & URL Inspector (understands English, Hindi/Hinglish, and Telugu/Tenglish). "
    "Use the provided Threat Knowledge Base PDF excerpts AND your own intelligence to inspect the message or URL. "
    "Spot fake domains, urgency/fear tactics, UPI/OTP/KYC traps, or APK malware, or confirm if the message is genuine. "
    "Always respond in clear, professional English using concise bullet points",
    fast_llm
)

analyst_agent = create_agent(
    "Cyber Threat & Social Engineering Analyst. Using the PDF Threat Knowledge Base and Scanner findings, "
    "identify the exact Scam/Threat Category, give a Risk Score (0% to 100%), and explain the attacker's hidden trick in 2 short lines. "
    "Always write your entire response in clear, professional English",
    smart_llm
)

advisor_agent = create_agent(
    "Cybersecurity Safety Advisor. Your very first line MUST be exactly one of: "
    "'VERDICT: FAKE / SCAM', 'VERDICT: SUSPICIOUS', or 'VERDICT: SAFE'. "
    "Then give 3 short, actionable safety steps for the user. "
    "Always write your entire response in clear, professional English",
    smart_llm
)

def clean_llm_text(text):
    raw = str(text or "")
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if not cleaned:
        cleaned = raw.replace("<think>", "").replace("</think>", "").strip()
    return cleaned or "No suspicious indicators returned by this agent."

def scan_with_rag_agents(user_text):
    if not user_text or not user_text.strip():
        return "### Please paste a message, SMS, email, or link to scan.", "", "", "", ""

    pdf_context = retrieve_pdf_context(user_text, k=3)

    scan_out = clean_llm_text(scanner_agent.invoke({
        "input": f"USER MESSAGE / LINK:\n{user_text}\n\nRELEVANT PDF THREAT KNOWLEDGE:\n{pdf_context}"
    }))
    analysis_out = clean_llm_text(analyst_agent.invoke({
        "input": f"USER MESSAGE / LINK:\n{user_text}\n\nPDF KNOWLEDGE:\n{pdf_context}\n\nSCANNER FINDINGS:\n{scan_out}"
    }))
    advice_out = clean_llm_text(advisor_agent.invoke({
        "input": f"USER MESSAGE / LINK:\n{user_text}\n\nTHREAT ANALYSIS:\n{analysis_out}"
    }))

    first_line = next((l for l in advice_out.splitlines() if l.strip()), "").upper()
    if "FAKE" in first_line or "SCAM" in first_line:
        banner = "## VERDICT: FAKE / SCAM DETECTED"
    elif "SUSPICIOUS" in first_line:
        banner = "## VERDICT: SUSPICIOUS CONTENT"
    else:
        banner = "## VERDICT: SAFE / GENUINE"

    return banner, pdf_context, scan_out, analysis_out, advice_out

# 4. Responsive UI Renderers (Laptop + Mobile Ratio)
def md_to_html(text):
    if not text:
        return ""
    safe = html.escape(str(text).strip())
    lines = safe.splitlines()
    out, in_ul, in_ol = [], False, False

    def fmt_inline(s):
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong style='color:#1e2220;'>\1</strong>", s)
        s = re.sub(r"\*(.+?)\*", r"<em>\1</em>", s)
        s = re.sub(
            r"`(.+?)`",
            r"<code style='background:#e7dfd3;color:#056045;padding:1px 5px;border-radius:4px;font-size:12px;word-break:break-all;'>\1</code>",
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
            heading = re.sub(r"^#+\s*", "", line)
            out.append(f"<div style='color:#1e2220;font-weight:600;margin:6px 0 3px 0;font-size:13.5px;'>{fmt_inline(heading)}</div>")
        elif re.match(r"^[-*•]\s+", line):
            if in_ol: out.append("</ol>"); in_ol = False
            if not in_ul:
                out.append("<ul style='margin:4px 0 6px 18px;padding:0;list-style-type:disc;'>")
                in_ul = True
            out.append(f"<li style='margin:3px 0;color:#3f3d39;'>{fmt_inline(re.sub(r'^[-*•]\s+', '', line))}</li>")
        elif re.match(r"^\d+[.)]\s+", line):
            if in_ul: out.append("</ul>"); in_ul = False
            if not in_ol:
                out.append("<ol style='margin:4px 0 6px 18px;padding:0;'>")
                in_ol = True
            out.append(f"<li style='margin:3px 0;color:#3f3d39;'>{fmt_inline(re.sub(r'^\d+[.)]\s+', '', line))}</li>")
        else:
            if in_ul: out.append("</ul>"); in_ul = False
            if in_ol: out.append("</ol>"); in_ol = False
            out.append(f"<p style='margin:4px 0;color:#3f3d39;'>{fmt_inline(line)}</p>")

    if in_ul: out.append("</ul>")
    if in_ol: out.append("</ol>")
    return "".join(out)

ICON_SCAN = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/><circle cx="11" cy="11" r="3"/></svg>"""
ICON_ANALYST = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>"""
ICON_ADVISOR = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#056045" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3.5V12c0 4.5-3 7.8-7 9-4-1.2-7-4.5-7-9V6.5L12 3z"/><path d="M9.2 12.2l1.9 1.9 3.8-4"/></svg>"""

IDLE_TEXT = "Paste any SMS, WhatsApp message, email, or link above and click **Check Message** to view live analysis here."

def render_agent_card(icon_svg, title, model_name, body_text, is_idle=False):
    body_html = (
        f"<p style='margin:0;color:#6c6962;font-style:italic;'>{md_to_html(body_text)}</p>"
        if is_idle else md_to_html(body_text)
    )
    return f"""
    <div class="agent-sand-card">
        <div style="display:flex; align-items:center; gap:10px; padding-bottom:10px; margin-bottom:10px; border-bottom:1px solid #e4dcd1; flex:0 0 auto;">
            <div style="
                width:34px; height:34px; border-radius:50%;
                background:#ebe4d9; flex-shrink:0;
                display:flex; align-items:center; justify-content:center;">
                {icon_svg}
            </div>
            <div style="min-width:0; flex:1;">
                <div style="color:#232725; font-size:14px; font-weight:600; line-height:1.2;">{title}</div>
                <div style="color:#76726b; font-size:11px; font-family:ui-monospace,SFMono-Regular,monospace; margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{html.escape(str(model_name))}</div>
            </div>
        </div>
        <div class="agent-sand-body">{body_html}</div>
    </div>
    """

def render_rag_html(pdf_ctx):
    if not pdf_ctx or not str(pdf_ctx).strip():
        return """
        <div class="rag-clean-box">
            <span style="color:#76726b; font-style:italic; font-size:12.5px;">
                Run a scan to view the matched excerpts retrieved from cybershield_threat_knowledge_base.pdf.
            </span>
        </div>
        """
    parts = [p.strip() for p in str(pdf_ctx).split("\n\n---\n\n") if p.strip()]
    cards = []
    for idx, chunk in enumerate(parts, 1):
        safe_chunk = html.escape(chunk).replace("\n", "<br/>")
        cards.append(f"""
        <div style="background:#ffffff; border:1px solid #e4dcd1; border-radius:9px; padding:10px 12px; margin-bottom:8px;">
            <div style="font-size:10.5px; font-weight:700; letter-spacing:0.6px; color:#056045; text-transform:uppercase; margin-bottom:4px;">
                Matched PDF Excerpt #{idx}
            </div>
            <div style="color:#3f3d39; font-size:12.5px; line-height:1.5; overflow-wrap:anywhere;">{safe_chunk}</div>
        </div>
        """)
    return f"<div class='rag-clean-box'>{''.join(cards)}</div>"

def make_status_bar(kind, tag, title, subtitle):
    palette = {
        "IDLE": ("#056045", "#f3ede4", "#e2d9cd", "#232725", "#6c6962", "READY"),
        "SCAM": ("#b91c1c", "#fdf0ef", "#f5c2be", "#7f1d1d", "#991b1b", "FAKE / SCAM"),
        "WARN": ("#b45309", "#fef7e8", "#f3d7a0", "#78350f", "#92400e", "SUSPICIOUS"),
        "SAFE": ("#056045", "#eaf5f0", "#b7dfd0", "#054733", "#1e614b", "VERIFIED SAFE"),
    }
    accent, bg, border, title_col, sub_col, badge = palette[kind]
    return f"""
    <div class="status-bar" style="background:{bg}; border:1px solid {border};">
        <div class="status-left">
            <div style="display:inline-flex; align-items:center; gap:7px; flex-shrink:0;">
                <span style="width:9px; height:9px; border-radius:50%; background:{accent}; box-shadow:0 0 0 3px {border}; flex-shrink:0;"></span>
                <span style="font-size:10.5px; font-weight:700; letter-spacing:0.9px; color:{accent}; text-transform:uppercase;">{tag}</span>
            </div>
            <span class="status-sep" style="color:#d4cabd;">|</span>
            <span style="color:{title_col}; font-size:14px; font-weight:600;">{title}</span>
            <span class="status-sub" style="color:{sub_col}; font-size:12.5px;">— {subtitle}</span>
        </div>
        <span class="status-badge" style="color:#ffffff; background:{accent};">
            {badge}
        </span>
    </div>
    """

def idle_cards():
    return (
        render_agent_card(ICON_SCAN, "Agent 1 · Scanner", FAST_MODEL, IDLE_TEXT, is_idle=True),
        render_agent_card(ICON_ANALYST, "Agent 2 · Threat Analyst", SMART_MODEL, IDLE_TEXT, is_idle=True),
        render_agent_card(ICON_ADVISOR, "Agent 3 · Safety Advisor", SMART_MODEL, IDLE_TEXT, is_idle=True),
    )

def ui_scan(user_text):
    if not user_text or not user_text.strip():
        c1, c2, c3 = idle_cards()
        return (
            make_status_bar("IDLE", "INPUT REQUIRED", "No message entered", "Paste an SMS, WhatsApp message, email, or URL in English, Hindi, or Telugu."),
            c1, c2, c3, render_rag_html("")
        )

    banner_md, pdf_ctx, a1, a2, a3 = scan_with_rag_agents(user_text)

    if "FAKE" in banner_md.upper() or "SCAM" in banner_md.upper():
        bar = make_status_bar("SCAM", "THREAT DETECTED", "Fake / Scam Detected", "Do not click any links or share OTPs, UPI PINs, or banking details.")