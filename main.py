import os
import re
import time
import asyncio
from typing import Optional
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
import httpx
from bs4 import BeautifulSoup

START_TIME = time.time()
HELPER_TOKEN = os.getenv("HELPER_TOKEN", "").strip()
UA = "HoshinoHelper/1.0 (+https://hoshino.go.altare.global)"

app = FastAPI(title="Hoshino Altare Helper", version="1.0.0")


def check_auth(x_helper_token: Optional[str]):
    if HELPER_TOKEN and (x_helper_token or "").strip() != HELPER_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid X-Helper-Token")


class FetchReq(BaseModel):
    url: str
    max_chars: int = 8000


class SearchReq(BaseModel):
    query: str
    limit: int = 8


@app.get("/")
def root():
    return {
        "ok": True,
        "service": "hoshino-altare-helper",
        "uptime_sec": int(time.time() - START_TIME),
        "auth_enabled": bool(HELPER_TOKEN),
        "endpoints": ["/health", "/fetch", "/search-multi"],
    }


@app.get("/health")
def health():
    return {
        "ok": True,
        "uptime_sec": int(time.time() - START_TIME),
    }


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
        soup = BeautifulSoup(r.text, "html.parser")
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
        return {
            "ok": True,
            "url": str(r.url),
            "title": title,
            "text": text[:max_chars],
            "links": links,
        }


async def _gh(client: httpx.AsyncClient, q: str, limit: int):
    r = await client.get(
        "https://api.github.com/search/repositories",
        params={"q": q, "sort": "updated", "per_page": min(limit, 8)},
        headers={"Accept": "application/vnd.github+json", "User-Agent": UA},
    )
    if r.status_code != 200:
        return []
    out = []
    for it in r.json().get("items", []):
        out.append({
            "source": "github",
            "title": it.get("full_name", ""),
            "url": it.get("html_url", ""),
            "snippet": (it.get("description") or "")[:240],
            "meta": f"stars:{it.get('stargazers_count', 0)}",
        })
    return out


async def _hn(client: httpx.AsyncClient, q: str, limit: int):
    r = await client.get(
        "https://hn.algolia.com/api/v1/search_by_date",
        params={"query": q, "tags": "story", "hitsPerPage": min(limit, 8)},
    )
    if r.status_code != 200:
        return []
    out = []
    for h in r.json().get("hits", []):
        u = h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}"
        out.append({
            "source": "hn",
            "title": h.get("title", ""),
            "url": u,
            "snippet": (h.get("story_text") or "")[:200],
            "meta": f"points:{h.get('points', 0)}",
        })
    return out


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
        if not d.get("title"):
            continue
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
        results = await asyncio.gather(
            _gh(client, q, lim),
            _hn(client, q, lim),
            _reddit(client, q, lim),
            return_exceptions=True,
        )
    merged = []
    seen = set()
    for batch in results:
        if isinstance(batch, list):
            for item in batch:
                u = item.get("url", "")
                if u and u not in seen:
                    seen.add(u)
                    merged.append(item)
    return {"ok": True, "query": q, "count": len(merged), "results": merged}
