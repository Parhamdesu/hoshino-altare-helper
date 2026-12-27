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

VERSION = "2.2.1"
app = FastAPI(title="Hoshino Altare Helper", version=VERSION)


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
        "version": VERSION,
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
        "version": VERSION,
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


# ============================================================
# v2.1.0: Multi-Source Day-1 Project Radar (10 keyless sources)
# ============================================================
RADAR_EXCLUDED = re.compile(r"\b(solana|sol|robinhood|pump\.fun|raydium|jupiter)\b", re.IGNORECASE)

def _check_auth(x_helper_token: Optional[str]):
    return check_auth(x_helper_token)

def _db():
    return sqlite3.connect(DB_PATH)

def _radar_allowed(text: str) -> bool:
    return not RADAR_EXCLUDED.search(text or "")

def _seen_radar(url: str) -> bool:
    if not url:
        return True
    try:
        conn = _db()
        conn.execute(
            "CREATE TABLE IF NOT EXISTS radar_seen (url TEXT PRIMARY KEY, seen_at INTEGER NOT NULL)"
        )
        cur = conn.execute("SELECT 1 FROM radar_seen WHERE url = ?", (url,))
        hit = cur.fetchone() is not None
        conn.close()
        return hit
    except Exception:
        return False

def _mark_radar_seen(urls: list[str]):
    try:
        now = int(time.time())
        conn = _db()
        conn.execute(
            "CREATE TABLE IF NOT EXISTS radar_seen (url TEXT PRIMARY KEY, seen_at INTEGER NOT NULL)"
        )
        conn.executemany(
            "INSERT OR IGNORE INTO radar_seen (url, seen_at) VALUES (?, ?)",
            [(u, now) for u in urls if u],
        )
        conn.commit()
        conn.close()
    except Exception:
        pass

class RadarReq(BaseModel):
    category: str = "all"   # all | web3 | ai | games | depin
    limit: int = 25
    only_new: bool = True

@app.post("/radar")
async def radar(req: RadarReq, x_helper_token: Optional[str] = Header(default=None)):
    _check_auth(x_helper_token)
    try:
        return await _radar_impl(req)
    except Exception as e:
        return {"ok": False, "count": 0, "sources_hit": {}, "items": [], "error": f"{type(e).__name__}: {e}"}

async def _radar_impl(req: RadarReq):
    cat = (req.category or "all").lower().strip()
    lim = max(5, min(int(req.limit or 25), 60))
    headers = {"User-Agent": "Mozilla/5.0 (compatible; HoshinoRadar/2.1)"}
    items: list[dict] = []
    source_stats: dict[str, int] = {}

    def add_item(source: str, title: str, url: str, summary: str = "", tag: str = ""):
        if not title or not url:
            return
        blob = f"{title} {summary} {url}"
        if not _radar_allowed(blob):
            return
        if req.only_new and _seen_radar(url):
            return
        items.append({"source": source, "title": title.strip()[:140], "url": url.strip(), "summary": (summary or "").strip()[:220], "tag": tag})
        source_stats[source] = source_stats.get(source, 0) + 1

    async with httpx.AsyncClient(timeout=8.0, follow_redirects=True, headers=headers) as client:
        async def fetch_defillama_protocols():
            try:
                r = await client.get("https://api.llama.fi/protocols")
                if r.status_code != 200:
                    return
                data = r.json()
                cutoff = time.time() - 14 * 86400
                recent = [p for p in data if (p.get("listedAt") or 0) >= cutoff]
                recent.sort(key=lambda p: p.get("listedAt") or 0, reverse=True)
                for p in recent[:12]:
                    chains = ", ".join((p.get("chains") or [])[:3])
                    add_item("DefiLlama", p.get("name", ""), p.get("url") or f"https://defillama.com/protocol/{p.get('slug','')}", f"{p.get('category','')} · {chains}", "web3")
            except Exception:
                pass

        async def fetch_defillama_raises():
            try:
                r = await client.get("https://api.llama.fi/raises")
                if r.status_code != 200:
                    return
                raises = (r.json().get("raises") or [])[-15:]
                raises.reverse()
                for x in raises[:8]:
                    amt = f"${x.get('amount')}M" if x.get("amount") else ""
                    add_item("DefiLlama-Raises", f"{x.get('name','')} ({x.get('round','')})", x.get("source") or "", f"{amt} · {x.get('category','')} · {', '.join((x.get('chains') or [])[:2])}", "web3")
            except Exception:
                pass

        async def fetch_github_fresh():
            try:
                q_map = {
                    "ai": "topic:ai-agent OR topic:mcp pushed:>2026-12-20",
                    "games": "onchain game OR web3 game pushed:>2026-12-15",
                    "depin": "depin OR decentralized vpn pushed:>2026-12-01",
                }
                q = q_map.get(cat, "topic:ai-agent OR topic:mcp OR topic:web3 OR topic:depin pushed:>2026-12-22")
                r = await client.get("https://api.github.com/search/repositories", params={"q": q, "sort": "updated", "order": "desc", "per_page": 10})
                if r.status_code != 200:
                    return
                for repo in r.json().get("items") or []:
                    add_item("GitHub", repo.get("full_name", ""), repo.get("html_url", ""), f"★{repo.get('stargazers_count',0)} · {repo.get('description') or ''}", "dev")
            except Exception:
                pass

        async def fetch_hn_show():
            try:
                r = await client.get("https://hn.algolia.com/api/v1/search_by_date", params={"tags": "show_hn", "hitsPerPage": 10})
                if r.status_code != 200:
                    return
                for h in r.json().get("hits") or []:
                    u = h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}"
                    add_item("Show HN", h.get("title", ""), u, f"▲{h.get('points',0)}", "ai")
            except Exception:
                pass

        async def fetch_hf_models():
            try:
                r = await client.get("https://huggingface.co/api/spaces", params={"sort": "likes", "direction": "-1", "limit": 8})
                if r.status_code != 200:
                    return
                for sp in r.json() or []:
                    sid = sp.get("id", "")
                    if sid:
                        add_item("HuggingFace", sid, f"https://huggingface.co/spaces/{sid}", f"♥{sp.get('likes',0)} · {sp.get('sdk','')}", "ai")
            except Exception:
                pass

        async def fetch_producthunt():
            try:
                r = await client.get("https://www.producthunt.com/feed")
                if r.status_code != 200:
                    return
                soup = BeautifulSoup(r.text, "html.parser")
                for e in soup.find_all("entry")[:8]:
                    t = e.find("title")
                    l = e.find("link")
                    href = l.get("href", "") if l else ""
                    if t and href:
                        add_item("ProductHunt", t.get_text(" ", strip=True), href, "", "launch")
            except Exception:
                pass

        async def fetch_reddit():
            subs = ["LocalLLaMA", "DePIN", "cryptogaming", "ethdev"]
            for sub in subs:
                try:
                    r = await client.get(f"https://www.reddit.com/r/{sub}/new.json?limit=4")
                    if r.status_code != 200:
                        continue
                    for ch in ((r.json().get("data") or {}).get("children") or []):
                        d = ch.get("data") or {}
                        u = d.get("url") or f"https://www.reddit.com{d.get('permalink','')}"
                        add_item(f"r/{sub}", d.get("title", ""), u, f"▲{d.get('ups',0)}", sub.lower())
                except Exception:
                    continue

        async def fetch_coingecko():
            try:
                r = await client.get("https://api.coingecko.com/api/v3/search/trending")
                if r.status_code != 200:
                    return
                for c in (r.json().get("coins") or [])[:6]:
                    it = c.get("item") or {}
                    slug = it.get("slug") or it.get("id", "")
                    add_item("CoinGecko", f"{it.get('name','')} ({it.get('symbol','')})", f"https://www.coingecko.com/en/coins/{slug}", f"Rank #{it.get('market_cap_rank') or '?'}", "web3")
            except Exception:
                pass

        async def fetch_devto():
            try:
                tag = "web3" if cat in ("web3", "games", "depin") else "ai"
                r = await client.get("https://dev.to/api/articles", params={"tag": tag, "top": 2, "per_page": 6})
                if r.status_code != 200:
                    return
                for a in r.json() or []:
                    add_item("Dev.to", a.get("title", ""), a.get("url", ""), a.get("description") or "", tag)
            except Exception:
                pass

        async def fetch_lobsters():
            try:
                r = await client.get("https://lobste.rs/newest.json")
                if r.status_code != 200:
                    return
                for s in (r.json() or [])[:6]:
                    add_item("Lobsters", s.get("title", ""), s.get("url") or s.get("comments_url", ""), ", ".join((s.get("tags") or [])[:3]), "dev")
            except Exception:
                pass

        await asyncio.gather(
            fetch_defillama_protocols(),
            fetch_defillama_raises(),
            fetch_github_fresh(),
            fetch_hn_show(),
            fetch_hf_models(),
            fetch_producthunt(),
            fetch_reddit(),
            fetch_coingecko(),
            fetch_devto(),
            fetch_lobsters(),
        )

    # Deduplicate within this batch & keep top lim
    seen_now = set()
    final_items = []
    for it in items:
        u = it["url"].split("?")[0].rstrip("/")
        if u in seen_now:
            continue
        seen_now.add(u)
        final_items.append(it)
        if len(final_items) >= lim:
            break

    if req.only_new and final_items:
        _mark_radar_seen([x["url"] for x in final_items])

    return {
        "ok": True,
        "count": len(final_items),
        "sources_hit": source_stats,
        "items": final_items,
    }


# ============================================================
# v2.1.0: Free Voice Synthesis (/tts via edge-tts, zero API key)
# ============================================================
TTS_VOICES = {
    "fa": "fa-IR-DilaraNeural",
    "fa_male": "fa-IR-FaridNeural",
    "ja": "ja-JP-NanamiNeural",
    "en": "en-US-AriaNeural",
}

class TTSReq(BaseModel):
    text: str
    lang: str = "fa"       # fa | ja | en | fa_male
    rate: str = "+0%"
    pitch: str = "+0Hz"

@app.post("/tts")
async def tts_synth(req: TTSReq, x_helper_token: Optional[str] = Header(default=None)):
    _check_auth(x_helper_token)
    txt = (req.text or "").strip()
    if not txt:
        raise HTTPException(status_code=400, detail="Empty text")
    txt = txt[:800]
    voice = TTS_VOICES.get((req.lang or "fa").lower().strip(), TTS_VOICES["fa"])
    try:
        import edge_tts
        comm = edge_tts.Communicate(text=txt, voice=voice, rate=req.rate or "+0%", pitch=req.pitch or "+0Hz")
        buf = bytearray()
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                buf.extend(chunk["data"])
        if not buf:
            raise HTTPException(status_code=500, detail="No audio generated")
        return {
            "ok": True,
            "voice": voice,
            "mime": "audio/mpeg",
            "bytes": len(buf),
            "base64": base64.b64encode(bytes(buf)).decode("ascii"),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS failed: {e}")


# ============================================================
# v2.2.0: Host-Powered Deep Research Engine (parallel, SQLite dedup)
# ============================================================
DEEP_TRACKS = {
    "ai_agents": {
        "label": "AI Agents & Open-Source Tools",
        "gh": "(topic:ai-agent OR topic:mcp OR \"coding agent\" OR \"headless browser\") created:>2026-12-20",
        "hn": "ai agent mcp",
        "subs": ["LocalLLaMA", "AI_Agents"],
        "devto": "ai",
    },
    "free_apis_hosts": {
        "label": "Free No-Card LLM APIs, Hosting & Sandboxes",
        "gh": "(\"free llm api\" OR \"agent sandbox\" OR \"free hosting\" OR \"openai compatible\") pushed:>2026-12-18",
        "hn": "free api hosting sandbox",
        "subs": ["selfhosted", "LocalLLaMA"],
        "devto": "opensource",
    },
    "web3_games": {
        "label": "Brand-New Onchain & Browser Games",
        "gh": "(\"onchain game\" OR \"web3 game\" OR \"browser game\" OR \"webgpu game\") pushed:>2026-12-15",
        "hn": "browser game webgpu",
        "subs": ["cryptogaming", "webgames"],
        "devto": "gamedev",
    },
    "depin_dvpn": {
        "label": "DePIN Nodes & Clean-IP dVPN",
        "gh": "(depin OR dvpn OR \"decentralized vpn\" OR \"residential proxy\" OR wireguard) pushed:>2026-12-15",
        "hn": "depin vpn proxy",
        "subs": ["DePIN", "ethdev"],
        "devto": "web3",
    },
    "web3_testnets": {
        "label": "New Web3 Testnets, Protocols & Airdrops",
        "gh": "(testnet OR airdrop OR \"l2\" OR \"onchain\") created:>2026-12-15",
        "hn": "web3 testnet protocol",
        "subs": ["ethdev", "defi"],
        "devto": "blockchain",
    },
}

class DeepResearchReq(BaseModel):
    topic: str = ""
    focus: str = "all"      # all | ai_agents | free_apis_hosts | web3_games | depin_dvpn | web3_testnets
    limit_per_track: int = 8
    only_new: bool = True

@app.post("/deep-research")
async def deep_research(req: DeepResearchReq, x_helper_token: Optional[str] = Header(default=None)):
    _check_auth(x_helper_token)
    try:
        return await _deep_research_impl(req)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "tracks": {}, "total_items": 0}

async def _deep_research_impl(req: DeepResearchReq):
    focus = (req.focus or "all").lower().strip()
    lim = max(3, min(int(req.limit_per_track or 8), 15))
    custom_topic = (req.topic or "").strip()
    selected = (
        {focus: DEEP_TRACKS[focus]}
        if focus in DEEP_TRACKS
        else DEEP_TRACKS
    )
    headers = {"User-Agent": "Mozilla/5.0 (compatible; HoshinoDeepResearch/2.2)"}
    tracks_out: dict[str, list[dict]] = {}
    sources_hit: dict[str, int] = {}
    new_urls: list[str] = []

    def push(track_key: str, bucket: list[dict], source: str, title: str, url: str, summary: str = ""):
        if not title or not url:
            return
        blob = f"{title} {summary} {url}"
        if not _radar_allowed(blob):
            return
        norm_url = url.split("?")[0].rstrip("/")
        if req.only_new and _seen_radar(norm_url):
            return
        if any(x["url"].split("?")[0].rstrip("/") == norm_url for x in bucket):
            return
        bucket.append({
            "source": source,
            "title": title.strip()[:140],
            "url": url.strip(),
            "summary": (summary or "").strip()[:260],
        })
        sources_hit[source] = sources_hit.get(source, 0) + 1
        new_urls.append(norm_url)

    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True, headers=headers) as client:
        async def run_track(tkey: str, cfg: dict):
            bucket: list[dict] = []
            gh_q = f"({custom_topic}) pushed:>2026-12-01" if custom_topic else cfg["gh"]
            hn_q = custom_topic if custom_topic else cfg["hn"]

            async def gh_job():
                try:
                    r = await client.get(
                        "https://api.github.com/search/repositories",
                        params={"q": gh_q, "sort": "stars" if not custom_topic else "updated", "order": "desc", "per_page": 10},
                    )
                    if r.status_code == 200:
                        for it in r.json().get("items") or []:
                            push(tkey, bucket, "GitHub", it.get("full_name", ""), it.get("html_url", ""), f"★{it.get('stargazers_count',0)} · {it.get('created_at','')[:10]} · {it.get('description') or ''}")
                except Exception:
                    pass

            async def hn_job():
                try:
                    r = await client.get(
                        "https://hn.algolia.com/api/v1/search_by_date",
                        params={"query": hn_q, "tags": "story", "hitsPerPage": 8},
                    )
                    if r.status_code == 200:
                        for h in r.json().get("hits") or []:
                            u = h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}"
                            push(tkey, bucket, "HN", h.get("title", ""), u, f"▲{h.get('points',0)} · {str(h.get('created_at',''))[:10]}")
                except Exception:
                    pass

            async def reddit_job():
                for sub in cfg["subs"]:
                    try:
                        r = await client.get(f"https://www.reddit.com/r/{sub}/new.json?limit=5")
                        if r.status_code == 200:
                            for ch in ((r.json().get("data") or {}).get("children") or []):
                                d = ch.get("data") or {}
                                u = d.get("url") or f"https://www.reddit.com{d.get('permalink','')}"
                                push(tkey, bucket, f"r/{sub}", d.get("title", ""), u, f"▲{d.get('ups',0)}")
                    except Exception:
                        continue

            async def devto_job():
                try:
                    r = await client.get("https://dev.to/api/articles", params={"tag": cfg["devto"], "top": 3, "per_page": 5})
                    if r.status_code == 200:
                        for a in r.json() or []:
                            push(tkey, bucket, "Dev.to", a.get("title", ""), a.get("url", ""), a.get("description") or "")
                except Exception:
                    pass

            await asyncio.gather(gh_job(), hn_job(), reddit_job(), devto_job())
            tracks_out[tkey] = bucket[:lim]

        async def extra_defi_job():
            if custom_topic or focus not in ("all", "web3_testnets"):
                return
            bucket = tracks_out.setdefault("web3_testnets", [])
            try:
                r = await client.get("https://api.llama.fi/protocols")
                if r.status_code == 200:
                    cutoff = time.time() - 10 * 86400
                    recent = [x for x in r.json() if (x.get("listedAt") or 0) >= cutoff]
                    recent.sort(key=lambda x: x.get("listedAt") or 0, reverse=True)
                    for x in recent[:8]:
                        push("web3_testnets", bucket, "DefiLlama", x.get("name", ""), x.get("url") or f"https://defillama.com/protocol/{x.get('slug','')}", f"{x.get('category','')} · {', '.join((x.get('chains') or [])[:3])}")
            except Exception:
                pass
            tracks_out["web3_testnets"] = bucket[:lim]

        async def extra_hf_job():
            if custom_topic or focus not in ("all", "ai_agents"):
                return
            bucket = tracks_out.setdefault("ai_agents", [])
            try:
                r = await client.get("https://huggingface.co/api/spaces", params={"sort": "lastModified", "direction": "-1", "limit": 8})
                if r.status_code == 200:
                    for sp in r.json() or []:
                        sid = sp.get("id", "")
                        if sid:
                            push("ai_agents", bucket, "HuggingFace", sid, f"https://huggingface.co/spaces/{sid}", f"♥{sp.get('likes',0)} · {sp.get('sdk','')}")
            except Exception:
                pass
            tracks_out["ai_agents"] = bucket[:lim]

        await asyncio.gather(
            *[run_track(k, v) for k, v in selected.items()],
            extra_defi_job(),
            extra_hf_job(),
        )

    if req.only_new and new_urls:
        _mark_radar_seen(list(set(new_urls)))

    total = sum(len(v) for v in tracks_out.values())
    return {
        "ok": True,
        "version": VERSION,
        "focus": focus,
        "custom_topic": custom_topic,
        "total_items": total,
        "sources_hit": sources_hit,
        "tracks": {k: {"label": DEEP_TRACKS[k]["label"], "items": v} for k, v in tracks_out.items() if v},
    }
