import os
import re
import io
import time
import base64
import sqlite3
import asyncio
from typing import Optional
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader
from PIL import Image

START_TIME = time.time()
HELPER_TOKEN = os.getenv("HELPER_TOKEN", "").strip()
DB_PATH = os.getenv("MEMORY_DB_PATH", "hoshino_memory.db")
UA = "HoshinoHelper/2.0 (+https://hoshino.go.altare.global)"

app = FastAPI(title="Hoshino Altare Helper", version="2.0.0")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT NOT NULL,
            tag TEXT DEFAULT 'note',
            text TEXT NOT NULL,
            created_at INTEGER NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_chat ON memories(chat_id, created_at DESC)")
    conn.commit()
    conn.close()


init_db()


def check_auth(x_helper_token: Optional[str]):
    if HELPER_TOKEN and (x_helper_token or "").strip() != HELPER_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid X-Helper-Token")


class FetchReq(BaseModel):
    url: str
    max_chars: int = 8000


class BrowseReq(BaseModel):
    url: str
    max_chars: int = 10000
    render_js: bool = True


class SearchReq(BaseModel):
    query: str
    limit: int = 8


class MemorySaveReq(BaseModel):
    chat_id: str
    text: str
    tag: str = "note"


class MemorySearchReq(BaseModel):
    chat_id: str
    query: str
    limit: int = 8


class MemoryListReq(BaseModel):
    chat_id: str
    limit: int = 15


class MemoryDeleteReq(BaseModel):
    chat_id: str
    id: int


class PdfReq(BaseModel):
    url: Optional[str] = None
    base64_pdf: Optional[str] = None
    max_chars: int = 12000


class StickerReq(BaseModel):
    url: Optional[str] = None
    base64_image: Optional[str] = None
    remove_white_bg: bool = True
    threshold: int = 238
    output_format: str = "WEBP"  # WEBP or PNG


@app.get("/")
def root():
    conn = sqlite3.connect(DB_PATH)
    total_mem = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    conn.close()
    return {
        "ok": True,
        "service": "hoshino-altare-helper",
        "version": "2.0.0",
        "uptime_sec": int(time.time() - START_TIME),
        "auth_enabled": bool(HELPER_TOKEN),
        "memories_count": total_mem,
        "endpoints": [
            "/health",
            "/fetch",
            "/browse",
            "/search-multi",
            "/memory/save",
            "/memory/search",
            "/memory/list",
            "/memory/delete",
            "/pdf/extract",
            "/sticker/make",
        ],
    }


@app.get("/health")
def health():
    return {
        "ok": True,
        "version": "2.0.0",
        "uptime_sec": int(time.time() - START_TIME),
    }


def _clean_html(html: str, url: str, max_chars: int):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "footer", "nav"]):
        tag.decompose()
    title = (soup.title.string or "").strip() if soup.title else ""
    text = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n", strip=True))
    links = []
    seen = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith("http") and href not in seen:
            seen.add(href)
            links.append({"text": a.get_text(" ", strip=True)[:80], "url": href})
        if len(links) >= 20:
            break
    return {"ok": True, "url": url, "title": title, "text": text[:max_chars], "links": links}


@app.post("/fetch")
async def fetch_page(req: FetchReq, x_helper_token: Optional[str] = Header(default=None)):
    check_auth(x_helper_token)
    url = req.url.strip()
    if not re.match(r"^https?://", url):
        raise HTTPException(status_code=400, detail="Only http/https URLs allowed")
    max_chars = max(500, min(req.max_chars, 25000))
    async with httpx.AsyncClient(follow_redirects=True, timeout=15.0, headers={"User-Agent": UA}) as client:
        r = await client.get(url)
        r.raise_for_status()
        ct = r.headers.get("content-type", "")
        if "html" not in ct.lower():
            return {"ok": True, "url": str(r.url), "title": "", "text": r.text[:max_chars], "links": []}
        return _clean_html(r.text, str(r.url), max_chars)


@app.post("/browse")
async def browse_page(req: BrowseReq, x_helper_token: Optional[str] = Header(default=None)):
    """Smart page reader: tries direct fetch, and falls back to Jina Reader for JS-heavy SPAs."""
    check_auth(x_helper_token)
    url = req.url.strip()
    if not re.match(r"^https?://", url):
        raise HTTPException(status_code=400, detail="Only http/https URLs allowed")
    max_chars = max(500, min(req.max_chars, 25000))

    async with httpx.AsyncClient(follow_redirects=True, timeout=20.0, headers={"User-Agent": UA}) as client:
        direct_out = None
        try:
            r = await client.get(url)
            if r.status_code < 400:
                ct = r.headers.get("content-type", "")
                if "html" in ct.lower():
                    direct_out = _clean_html(r.text, str(r.url), max_chars)
                else:
                    return {"ok": True, "mode": "direct", "url": str(r.url), "title": "", "text": r.text[:max_chars], "links": []}
        except Exception:
            pass

        if direct_out and len(direct_out["text"]) >= 450 and not req.render_js:
            direct_out["mode"] = "direct"
            return direct_out

        # For JS-heavy or thin pages, use Jina Reader (renders SPA cleanly without crashing container!)
        if req.render_js and (not direct_out or len(direct_out["text"]) < 500):
            try:
                jr = await client.get(f"https://r.jina.ai/{url}", timeout=22.0, headers={"User-Agent": UA})
                if jr.status_code == 200 and len(jr.text.strip()) > 120:
                    return {
                        "ok": True,
                        "mode": "js_reader",
                        "url": url,
                        "title": direct_out["title"] if direct_out else "",
                        "text": jr.text.strip()[:max_chars],
                        "links": direct_out["links"] if direct_out else [],
                    }
            except Exception:
                pass

        if direct_out:
            direct_out["mode"] = "direct"
            return direct_out
        raise HTTPException(status_code=502, detail="Could not read page")


async def _gh(client: httpx.AsyncClient, q: str, limit: int):
    r = await client.get(
        "https://api.github.com/search/repositories",
        params={"q": q, "sort": "updated", "per_page": min(limit, 8)},
        headers={"Accept": "application/vnd.github+json", "User-Agent": UA},
    )
    if r.status_code != 200:
        return []
    return [
        {
            "source": "github",
            "title": it.get("full_name", ""),
            "url": it.get("html_url", ""),
            "snippet": (it.get("description") or "")[:240],
            "meta": f"stars:{it.get('stargazers_count', 0)}",
        }
        for it in r.json().get("items", [])
    ]


async def _hn(client: httpx.AsyncClient, q: str, limit: int):
    r = await client.get(
        "https://hn.algolia.com/api/v1/search_by_date",
        params={"query": q, "tags": "story", "hitsPerPage": min(limit, 8)},
    )
    if r.status_code != 200:
        return []
    return [
        {
            "source": "hn",
            "title": h.get("title", ""),
            "url": h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}",
            "snippet": (h.get("story_text") or "")[:200],
            "meta": f"points:{h.get('points', 0)}",
        }
        for h in r.json().get("hits", [])
    ]


async def _reddit(client: httpx.AsyncClient, q: str, limit: int):
    r = await client.get(
        "https://www.reddit.com/search.json",
        params={"q": q, "sort": "new", "limit": min(limit, 8)},
        headers={"User-Agent": UA},
    )
    if r.status_code != 200:
        return []
    out = []
    for c in r.json().get("data", {}).get("children", []):
        d = c.get("data", {})
        if d.get("title"):
            out.append({
                "source": "reddit",
                "title": d.get("title", ""),
                "url": "https://www.reddit.com" + d.get("permalink", ""),
                "snippet": (d.get("selftext") or "")[:220],
                "meta": f"r/{d.get('subreddit', '')}",
            })
    return out


@app.post("/search-multi")
async def search_multi(req: SearchReq, x_helper_token: Optional[str] = Header(default=None)):
    check_auth(x_helper_token)
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="query is required")
    lim = max(2, min(req.limit, 10))
    async with httpx.AsyncClient(follow_redirects=True, timeout=12.0, headers={"User-Agent": UA}) as client:
        results = await asyncio.gather(_gh(client, q, lim), _hn(client, q, lim), _reddit(client, q, lim), return_exceptions=True)
    merged, seen = [], set()
    for batch in results:
        if isinstance(batch, list):
            for item in batch:
                u = item.get("url", "")
                if u and u not in seen:
                    seen.add(u)
                    merged.append(item)
    return {"ok": True, "query": q, "count": len(merged), "results": merged}


# ==================== LONG-TERM MEMORY (SQLite) ====================
@app.post("/memory/save")
def memory_save(req: MemorySaveReq, x_helper_token: Optional[str] = Header(default=None)):
    check_auth(x_helper_token)
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute(
        "INSERT INTO memories(chat_id, tag, text, created_at) VALUES (?, ?, ?, ?)",
        (str(req.chat_id), str(req.tag or "note")[:40], text[:2000], int(time.time())),
    )
    mid = cur.lastrowid
    conn.commit()
    conn.close()
    return {"ok": True, "id": mid, "saved": text[:120]}


@app.post("/memory/search")
def memory_search(req: MemorySearchReq, x_helper_token: Optional[str] = Header(default=None)):
    check_auth(x_helper_token)
    q = req.query.strip()
    lim = max(1, min(req.limit, 25))
    terms = [t for t in re.split(r"\s+", q) if t][:6]
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    if terms:
        cond = " OR ".join(["text LIKE ? OR tag LIKE ?"] * len(terms))
        params = [str(req.chat_id)]
        for t in terms:
            like = f"%{t}%"
            params.extend([like, like])
        params.append(lim)
        rows = conn.execute(
            f"SELECT id, tag, text, created_at FROM memories WHERE chat_id=? AND ({cond}) ORDER BY created_at DESC LIMIT ?",
            params,
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT id, tag, text, created_at FROM memories WHERE chat_id=? ORDER BY created_at DESC LIMIT ?",
            (str(req.chat_id), lim),
        ).fetchall()
    conn.close()
    return {"ok": True, "count": len(rows), "memories": [dict(r) for r in rows]}


@app.post("/memory/list")
def memory_list(req: MemoryListReq, x_helper_token: Optional[str] = Header(default=None)):
    check_auth(x_helper_token)
    lim = max(1, min(req.limit, 50))
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, tag, text, created_at FROM memories WHERE chat_id=? ORDER BY created_at DESC LIMIT ?",
        (str(req.chat_id), lim),
    ).fetchall()
    conn.close()
    return {"ok": True, "count": len(rows), "memories": [dict(r) for r in rows]}


@app.post("/memory/delete")
def memory_delete(req: MemoryDeleteReq, x_helper_token: Optional[str] = Header(default=None)):
    check_auth(x_helper_token)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute("DELETE FROM memories WHERE chat_id=? AND id=?", (str(req.chat_id), int(req.id)))
    conn.commit()
    conn.close()
    return {"ok": True, "deleted": cur.rowcount}


# ==================== PDF EXTRACTOR ====================
@app.post("/pdf/extract")
async def pdf_extract(req: PdfReq, x_helper_token: Optional[str] = Header(default=None)):
    check_auth(x_helper_token)
    raw: Optional[bytes] = None
    if req.base64_pdf:
        raw = base64.b64decode(req.base64_pdf)
    elif req.url and re.match(r"^https?://", req.url.strip()):
        async with httpx.AsyncClient(follow_redirects=True, timeout=20.0, headers={"User-Agent": UA}) as client:
            r = await client.get(req.url.strip())
            r.raise_for_status()
            raw = r.content
    else:
        raise HTTPException(status_code=400, detail="Provide url or base64_pdf")

    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF too large (max 20 MB)")
    reader = PdfReader(io.BytesIO(raw))
    pages_text = []
    max_chars = max(500, min(req.max_chars, 30000))
    total = 0
    for idx, page in enumerate(reader.pages, 1):
        txt = (page.extract_text() or "").strip()
        if txt:
            chunk = f"--- Page {idx} ---\n{txt}"
            pages_text.append(chunk)
            total += len(chunk)
            if total >= max_chars:
                break
    return {
        "ok": True,
        "pages": len(reader.pages),
        "text": "\n\n".join(pages_text)[:max_chars],
    }


# ==================== TELEGRAM 512x512 STICKER MAKER ====================
@app.post("/sticker/make")
async def sticker_make(req: StickerReq, x_helper_token: Optional[str] = Header(default=None)):
    check_auth(x_helper_token)
    raw: Optional[bytes] = None
    if req.base64_image:
        raw = base64.b64decode(req.base64_image)
    elif req.url and re.match(r"^https?://", req.url.strip()):
        async with httpx.AsyncClient(follow_redirects=True, timeout=15.0, headers={"User-Agent": UA}) as client:
            r = await client.get(req.url.strip())
            r.raise_for_status()
            raw = r.content
    else:
        raise HTTPException(status_code=400, detail="Provide url or base64_image")

    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    if req.remove_white_bg:
        th = max(180, min(req.threshold, 254))
        datas = img.getdata()
        new_data = []
        for item in datas:
            if item[0] >= th and item[1] >= th and item[2] >= th:
                new_data.append((255, 255, 255, 0))
            else:
                new_data.append(item)
        img.putdata(new_data)
        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)

    # Fit inside 512x512 (Telegram sticker requirement: one side exactly 512px)
    w, h = img.size
    scale = 512.0 / max(w, h)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    img = img.resize(new_size, Image.Resampling.LANCZOS)

    fmt = "PNG" if req.output_format.upper() == "PNG" else "WEBP"
    buf = io.BytesIO()
    save_kwargs = {"lossless": True} if fmt == "WEBP" else {}
    img.save(buf, format=fmt, **save_kwargs)
    out_bytes = buf.getvalue()
    return {
        "ok": True,
        "format": fmt,
        "width": img.size[0],
        "height": img.size[1],
        "bytes": len(out_bytes),
        "base64": base64.b64encode(out_bytes).decode("ascii"),
    }
