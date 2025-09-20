import os, io, uuid, re, requests
from typing import Optional
from fastapi import FastAPI, Request, Form, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv

# --- Externe KI (optional) ---
from openai import OpenAI

# Datei-Parsing
from pdfminer.high_level import extract_text as pdf_extract_text
from docx import Document as DocxDocument
from docx import Document
from docxtpl import DocxTemplate

# HTML-Parsing
from bs4 import BeautifulSoup
from readability import Document as ReadabilityDoc

# PDF Export
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm

load_dotenv()
OPENAI_API_KEY=os.getenv('OPENAI_API_KEY')
OPENAI_MODEL=os.getenv('OPENAI_MODEL','gpt-4o-mini')
DEMO_MODE=os.getenv('DEMO_MODE','0')=='1'

client=OpenAI(api_key=OPENAI_API_KEY) if (OPENAI_API_KEY and not DEMO_MODE) else None

app=FastAPI()
app.mount('/static',StaticFiles(directory='app/static'),name='static')
templates=Jinja2Templates(directory='app/templates')

def read_prompt(name):
    with open(f'app/prompts/{name}.txt', encoding='utf-8') as f:
        return f.read()

# -------- Hilfsfunktionen Ausgabe ----------
def to_docx_bytes(text: str) -> bytes:
    doc = Document()
    for line in text.splitlines():
        doc.add_paragraph(line)
    b = io.BytesIO(); doc.save(b); b.seek(0); return b.read()

def to_pdf_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w,h=A4; x,y=2*cm,h-2*cm
    for line in text.splitlines():
        if y<2*cm: c.showPage(); y=h-2*cm
        c.drawString(x,y,line[:110]); y-=14
    c.save(); buf.seek(0); return buf.read()

# ---------- Upload/Fetch ----------
def parse_pdf_bytes(data: bytes) -> str:
    with io.BytesIO(data) as bio:
        return (pdf_extract_text(bio) or "").strip()

def parse_docx_bytes(data: bytes) -> str:
    tmp="/tmp/_upload.docx"
    with open(tmp,"wb") as w: w.write(data)
    d=DocxDocument(tmp)
    return "\n".join(p.text for p in d.paragraphs).strip()

def fetch_job_text_from_url(url: str, timeout=10) -> str:
    try:
        if not url.lower().startswith(("http://","https://")): return ""
        resp=requests.get(url, timeout=timeout, headers={
            "User-Agent":"Mozilla/5.0 (Macintosh; Intel Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17 Safari/605.1.15"
        })
        if resp.status_code!=200 or not resp.text: return ""
        doc=ReadabilityDoc(resp.text); html=doc.summary()
        soup=BeautifulSoup(html,"lxml")
        text=soup.get_text("\n")
        text=re.sub(r"\n{3,}","\n\n",text).strip()
        return text[:20000]
    except Exception:
        return ""

# ---------- KI Aufruf / Demo ----------
def llm_complete(sys_prompt,user_prompt):
    if DEMO_MODE:
        # sehr einfacher, kostenloser Generator
        resume = "⭐ DEMO-Antwort (ohne Kosten)\n\n"
        # ein paar Stichpunkte extrahieren
        jt = re.findall(r"(?:Job|JOB).*?:\n(.*)", user_prompt, re.I)
        resume += "• Zielstelle: " + (jt[0][:120] if jt else "–") + "\n"
        resume += "• Fokus-Skills (geschätzt): " + (", ".join(sorted(set(re.findall(r"(Python|Excel|Sales|Marketing|SQL|Cloud|Kunden|Projekt)", user_prompt, re.I)))) or "Allgemein") + "\n"
        resume += "\nAbschnitt «Profil»:\nErgebnisorientierte Kandidatin mit passender Erfahrung für die Zielrolle. Stärken in Kommunikation, Ownership und schneller Einarbeitung.\n"
        resume += "\nAbschnitt «Erfahrung»:\n– Relevante Stationen werden auf die Anforderungen gespiegelt (Leadership, KPIs, Tools).\n– Messbare Resultate (z. B. +25% Reichweite, −15% Kosten, +3M Umsatz-Pipeline).\n"
        resume += "\nAbschnitt «Skills»:\nHard Skills & Tools passend zur Anzeige; Soft Skills kurz und prägnant.\n"
        return resume
    if not client:
        return "❗️ Kein OpenAI-Key aktiv und DEMO_MODE=0. Setze DEMO_MODE=1 oder trage einen gültigen Key in .env ein."
    try:
        r=client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{'role':'system','content':sys_prompt},{'role':'user','content':user_prompt}],
            temperature=0.4
        )
        return r.choices[0].message.content
    except Exception as e:
        msg=str(e)
        if "invalid_api_key" in msg or "Incorrect API key" in msg:
            return "❌ Dein OpenAI-API-Key ist ungültig. Prüfe .env (genau ein 'sk-' am Anfang)."
        if "insufficient_quota" in msg or "You exceeded your current quota" in msg:
            return "⛽️ Dein OpenAI-Guthaben ist aufgebraucht / Billing nicht aktiviert."
        return f"⚠️ Unerwarteter Fehler vom KI-Dienst: {msg}"

app=FastAPI()
app.mount('/static',StaticFiles(directory='app/static'),name='static')
templates=Jinja2Templates(directory='app/templates')

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/tools/application", response_class=HTMLResponse)
async def page_application(request: Request):
    return templates.TemplateResponse("application.html", {"request": request})

@app.get("/tools/interview", response_class=HTMLResponse)
async def page_interview(request: Request):
    return templates.TemplateResponse("interview.html", {"request": request})

@app.get("/dashboard", response_class=HTMLResponse)
async def page_dashboard(request: Request):
    return templates.TemplateResponse("dashboard.html", {"request": request})


@app.post("/generate", response_class=HTMLResponse)
async def generate(request: Request,
                   resume_text: str = Form(""),
                   job_text: str = Form(""),
                   job_url: str = Form(""),
                   length: str = Form("auto"),
                   linkedin_file: Optional[UploadFile] = File(None),
                   template_docx: Optional[UploadFile] = File(None)):
    # LinkedIn Upload
    if linkedin_file is not None and linkedin_file.filename:
        data=linkedin_file.file.read(); fn=(linkedin_file.filename or "").lower()
        parsed = parse_pdf_bytes(data) if fn.endswith(".pdf") else (parse_docx_bytes(data) if fn.endswith(".docx") else "")
        if parsed: resume_text=(resume_text+"\n\n"+parsed).strip()

    # Job-URL
    if job_url:
        fetched=fetch_job_text_from_url(job_url)
        if fetched: job_text=(job_text+"\n\n"+fetched).strip()

    resume_sys=read_prompt('resume'); cover_sys=read_prompt('cover')
    resume_out = llm_complete(resume_sys, f"USER RESUME:\n{resume_text}\n\nJOB DESCRIPTION:\n{job_text}\n\nCONSTRAINTS: {length}")
    cover_out  = llm_complete(cover_sys,  f"RESUME (TAILORED):\n{resume_out}\n\nJOB DESCRIPTION:\n{job_text}")

    has_template = template_docx is not None and template_docx.filename
    global _TEMPLATE_CACHE_PATH; _TEMPLATE_CACHE_PATH=None
    if has_template:
        tmp_path=f"/tmp/template_{uuid.uuid4().hex}.docx"
        with open(tmp_path,"wb") as w: w.write(template_docx.file.read())
        _TEMPLATE_CACHE_PATH=tmp_path

    return templates.TemplateResponse("results.html", {
        "request": request,
        "resume_out": resume_out,
        "cover_out":  cover_out,
        "resume_template_available": bool(has_template),
        "cover_template_available":  bool(has_template)
    })

@app.post("/download/docx")
async def download_docx(content: str = Form(...), filename: str = Form("Document.docx")):
    data=to_docx_bytes(content)
    return StreamingResponse(io.BytesIO(data),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

@app.post("/download/pdf")
async def download_pdf(content: str = Form(...), filename: str = Form("Document.pdf")):
    data=to_pdf_bytes(content)
    return StreamingResponse(io.BytesIO(data),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

@app.post("/download/template-docx")
async def download_template_docx(content: str = Form(...), filename: str = Form("Document.docx")):
    global _TEMPLATE_CACHE_PATH
    if not _TEMPLATE_CACHE_PATH or not os.path.exists(_TEMPLATE_CACHE_PATH):
        data=to_docx_bytes(content)
    else:
        tpl=DocxTemplate(_TEMPLATE_CACHE_PATH); tpl.render({"CONTENT": content})
        bio=io.BytesIO(); tpl.save(bio); bio.seek(0); data=bio.read()
    return StreamingResponse(io.BytesIO(data),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

@app.post("/interview-generate", response_class=HTMLResponse)
async def interview_generate(request: Request,
                             resume_text: str = Form(""),
                             job_text: str = Form(""),
                             job_url: str = Form(""),
                             linkedin_file: Optional[UploadFile] = File(None)):
    # LinkedIn Upload verarbeiten
    if linkedin_file is not None and linkedin_file.filename:
        data = linkedin_file.file.read()
        fn = (linkedin_file.filename or "").lower()
        parsed = ""
        if fn.endswith(".pdf"):
            parsed = parse_pdf_bytes(data)
        elif fn.endswith(".docx"):
            parsed = parse_docx_bytes(data)
        if parsed:
            resume_text = (resume_text + "\n\n" + parsed).strip()

    # Job-URL optional laden
    if job_url:
        fetched = fetch_job_text_from_url(job_url)
        if fetched:
            job_text = (job_text + "\n\n" + fetched).strip()

    # Prompt laden & LLM aufrufen
    interview_sys = read_prompt('interview')
    interview_out = llm_complete(interview_sys,
        f"CANDIDATE RESUME:\n{resume_text}\n\nJOB DESCRIPTION:\n{job_text}")

    return templates.TemplateResponse("interview_results.html", {
        "request": request,
        "interview_out": interview_out
    })
