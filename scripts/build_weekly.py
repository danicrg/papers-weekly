#!/usr/bin/env python3
"""
Rank last-N-day arXiv ML papers by free community signals.

Signals (per paper):
  - Hugging Face Daily Papers upvotes            (/api/papers/{id}, one call per paper)
  - Hugging Face linked models/datasets/Spaces   (same call)
  - GitHub stars of the linked repo              (same call)
  - Hacker News points + comments                (bulk Algolia search, a few calls total)
  - Reddit score + comments                      (bulk OAuth listings, optional: REDDIT_CLIENT_ID/REDDIT_SECRET)
  - Bluesky likes/reposts/quotes/replies         (bulk search, optional: BSKY_HANDLE/BSKY_APP_PASSWORD)

Social sources are fetched in bulk (all arXiv links posted in the window) and joined
to papers by arXiv id, instead of searching once per paper.
"""
import os, re, json, time, math, html, datetime, urllib.parse, threading
from collections import deque, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import requests
import feedparser
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# -------- Config --------
CATEGORIES = ["cs.LG", "cs.AI", "stat.ML"]
DAYS_BACK = int(os.getenv("DAYS_BACK", "7"))
TOP_N = int(os.getenv("TOP_N", "50"))
OUT_PATH = os.getenv("OUT_PATH", "public/generated/weekly.json")
ARXIV_PAGE = 200
UA = "papers-weekly/0.6 (https://github.com/danicrg/papers-weekly)"

# Score = sum_k WEIGHT_k * log1p(signal_k / SCALE_k).
#  - log: one viral source can't drown everything else.
#  - SCALE: the count at which a signal starts to mean something, so noise near zero
#    (a 2-point HN submission, 1 upvote, a few stars) adds almost nothing.
#  - WEIGHT: how paper-specific the signal is.
WEIGHTS = {
    "hf_upvotes": 1.0,   # curated ML-paper votes: the most direct signal
    "hn": 1.0,           # points + comments
    "reddit": 0.8,       # score + comments
    "bsky": 0.8,         # likes + reposts + quotes + replies
    "hf_repos": 0.5,     # models + datasets + Spaces tagging the paper (capped, easy to inflate)
    "gh_stars": 0.3,     # repo-level, often predates the paper
}
SCALES = {"hf_upvotes": 5, "hn": 10, "reddit": 20, "bsky": 10, "hf_repos": 2, "gh_stars": 50}
HF_REPOS_CAP = 10

# HF anonymous API limit is 500 req / 5 min (1000 with a free token).
HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_MAX_PER_5MIN = int(os.getenv("HF_MAX_PER_5MIN", "950" if HF_TOKEN else "480"))
HF_WORKERS = int(os.getenv("HF_WORKERS", "8"))

SUBREDDITS = ["MachineLearning", "LocalLLaMA", "singularity", "artificial", "learnmachinelearning"]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA})

# arXiv id from arxiv/alphaxiv/HF-paper links or "arXiv:XXXX.XXXXX" text; version suffix dropped.
ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|html)/|alphaxiv\.org/(?:abs|overview)/|huggingface\.co/papers/|arxiv:\s*)"
    r"(\d{4}\.\d{4,5})",
    re.I,
)


def extract_ids(*texts: Optional[str]) -> set:
    out = set()
    for t in texts:
        if t:
            out.update(ID_RE.findall(html.unescape(t)))
    return out


class RateLimiter:
    """Thread-safe sliding-window limiter: at most max_calls per period seconds."""
    def __init__(self, max_calls: int, period: float):
        self.max_calls, self.period = max_calls, period
        self._times: deque = deque()
        self._lock = threading.Lock()

    def wait(self):
        while True:
            with self._lock:
                now = time.time()
                while self._times and now - self._times[0] >= self.period:
                    self._times.popleft()
                if len(self._times) < self.max_calls:
                    self._times.append(now)
                    return
                sleep_for = self.period - (now - self._times[0])
            time.sleep(max(0.01, sleep_for))


def get_json(url, params=None, headers=None, limiter: Optional[RateLimiter] = None,
             retries=5, timeout=30, ok404=False):
    """GET with retry on 429/5xx (honors Retry-After and HF's RateLimit header)."""
    for attempt in range(1, retries + 1):
        if limiter:
            limiter.wait()
        try:
            r = SESSION.get(url, params=params, headers=headers, timeout=timeout)
        except requests.RequestException as ex:
            print(f"[http] {url}: {ex} (attempt {attempt}/{retries})")
            time.sleep(min(2 ** attempt, 30))
            continue
        if r.status_code == 404 and ok404:
            return None
        if r.status_code == 429 or 500 <= r.status_code < 600:
            wait = r.headers.get("Retry-After")
            m = re.search(r"t=(\d+)", r.headers.get("RateLimit", ""))
            wait_s = float(wait) if wait else (float(m.group(1)) + 1 if m else min(2 ** attempt, 60))
            print(f"[http] {r.status_code} {url.split('?')[0]}, sleeping {wait_s:.0f}s (attempt {attempt}/{retries})")
            time.sleep(wait_s)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"GET failed after {retries} retries: {url}")


# -------- Time helpers --------
def utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

def days_ago(n: int) -> datetime.datetime:
    return utc_now() - datetime.timedelta(days=n)


# -------- arXiv --------
def _fetch_category_since(category: str, since_dt: datetime.datetime) -> list:
    start, out = 0, []
    while True:
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({
            "search_query": f"cat:{category}",
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "start": start,
            "max_results": ARXIV_PAGE,
        })
        # arXiv intermittently returns an empty page (or times out) mid-pagination even
        # though more results exist; retry instead of treating it as the end.
        feed = None
        for attempt in range(1, 7):
            try:
                feed = feedparser.parse(SESSION.get(url, timeout=60).text)
            except requests.RequestException as ex:
                print(f"[arxiv] {category} start={start}: {ex}")
                feed = None
            total = int(getattr(feed, "feed", {}).get("opensearch_totalresults", 0) or 0) if feed else 0
            if feed and (feed.entries or (total and start >= total)):
                break
            print(f"[arxiv] {category} start={start}: empty page, retry {attempt}/6")
            time.sleep(5 * attempt)
        if not feed or not feed.entries:
            if total and start >= total:
                break  # genuinely past the last result
            # Fail rather than rank a partial week; the previous feed stays published.
            raise RuntimeError(f"arXiv kept returning empty pages for {category} at start={start}")
        stop = False
        for e in feed.entries:
            pub = e.get("published") or e.get("updated")
            if datetime.datetime.strptime(pub[:19], "%Y-%m-%dT%H:%M:%S") < since_dt:
                stop = True
                break
            out.append(e)
        if stop:
            break
        start += ARXIV_PAGE
        time.sleep(3.2)  # arXiv asks for >= 3s between calls
    return out


def fetch_papers(since_dt: datetime.datetime) -> List[Dict[str, Any]]:
    papers: Dict[str, Dict[str, Any]] = {}
    for cat in CATEGORIES:
        for e in _fetch_category_since(cat, since_dt):
            m = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", e.get("id", ""))
            if not m or m.group(1) in papers:
                continue
            pid = m.group(1)
            papers[pid] = {
                "id": pid,
                "title": " ".join((e.get("title") or "").split()),
                "authors": [a.get("name") for a in e.get("authors", [])],
                "abs_url": f"https://arxiv.org/abs/{pid}",
                "pdf_url": f"https://arxiv.org/pdf/{pid}",
                "published": e.get("published") or e.get("updated"),
            }
        time.sleep(3.2)

    # Keep last run's papers that are still in the window (guards against a flaky arXiv page).
    n = len(papers)
    try:
        with open(OUT_PATH, encoding="utf-8") as f:
            for p in json.load(f).get("papers", []):
                pub = p.get("published")
                if pub and p["id"] not in papers and \
                        datetime.datetime.strptime(pub[:19], "%Y-%m-%dT%H:%M:%S") >= since_dt:
                    papers[p["id"]] = {k: p[k] for k in ("id", "title", "authors", "abs_url", "pdf_url", "published")}
    except (OSError, ValueError, KeyError):
        pass
    if len(papers) > n:
        print(f"[arxiv] re-added {len(papers) - n} papers from previous feed")
    return list(papers.values())


# -------- Hacker News (Algolia, bulk) --------
def fetch_hn(since_dt: datetime.datetime) -> Dict[str, Dict[str, Any]]:
    """All HN stories (and comments) since since_dt that link an arXiv-like URL, keyed by arXiv id."""
    since_ts = int(since_dt.replace(tzinfo=datetime.timezone.utc).timestamp())
    agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"points": 0, "comments": 0, "stories": 0,
                                                          "mentions": 0, "top_story": None, "_top": -1})
    seen = set()

    def pages(query, tags, restrict=None):
        page = 0
        while True:
            params = {"query": query, "tags": tags, "hitsPerPage": 1000, "page": page,
                      "numericFilters": f"created_at_i>{since_ts}"}
            if restrict:
                params["restrictSearchableAttributes"] = restrict
            js = get_json("https://hn.algolia.com/api/v1/search_by_date", params)
            yield from js.get("hits", [])
            page += 1
            if page >= js.get("nbPages", 0):
                break

    for domain in ("arxiv.org", "alphaxiv.org", "huggingface.co/papers"):
        for h in pages(domain, "story", restrict="url"):
            if h["objectID"] in seen:
                continue
            seen.add(h["objectID"])
            pts, nc = h.get("points") or 0, h.get("num_comments") or 0
            for pid in extract_ids(h.get("url"), h.get("story_text")):
                a = agg[pid]
                a["points"] += pts
                a["comments"] += nc
                a["stories"] += 1
                if pts > a["_top"]:
                    a["_top"] = pts
                    a["top_story"] = f"https://news.ycombinator.com/item?id={h['objectID']}"

    # Comments that link the paper inside other threads: a weaker, separate count.
    for h in pages("arxiv.org", "comment"):
        for pid in extract_ids(h.get("comment_text")):
            agg[pid]["mentions"] += 1

    for a in agg.values():
        a.pop("_top", None)
    print(f"[hn] {len(seen)} stories, {len(agg)} arXiv ids")
    return dict(agg)


# -------- Reddit (OAuth, bulk, optional) --------
def reddit_token(client_id: str, client_secret: str) -> Optional[str]:
    r = requests.post(
        "https://www.reddit.com/api/v1/access_token",
        auth=requests.auth.HTTPBasicAuth(client_id, client_secret),
        data={"grant_type": "client_credentials"},
        headers={"User-Agent": UA},
        timeout=20,
    )
    if not r.ok:
        print(f"[reddit] token failed ({r.status_code}): {r.text[:200]}")
        return None
    return r.json().get("access_token")


def aggregate_reddit_posts(posts: List[dict]) -> Dict[str, Dict[str, Any]]:
    agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"score": 0, "comments": 0, "posts": 0,
                                                          "top_post": None, "_top": -1})
    seen = set()
    for d in posts:
        if d.get("name") in seen:
            continue
        seen.add(d.get("name"))
        for pid in extract_ids(d.get("url"), d.get("selftext"), d.get("title")):
            a = agg[pid]
            a["score"] += max(0, d.get("score") or 0)
            a["comments"] += d.get("num_comments") or 0
            a["posts"] += 1
            if (d.get("score") or 0) > a["_top"]:
                a["_top"] = d.get("score") or 0
                a["top_post"] = "https://www.reddit.com" + d.get("permalink", "")
    for a in agg.values():
        a.pop("_top", None)
    return dict(agg)


def fetch_reddit(since_dt: datetime.datetime) -> Dict[str, Dict[str, Any]]:
    cid, secret = os.getenv("REDDIT_CLIENT_ID", ""), os.getenv("REDDIT_SECRET", "")
    if not (cid and secret):
        print("[reddit] no credentials, skipping")
        return {}
    token = reddit_token(cid, secret)
    if not token:
        return {}
    headers = {"Authorization": f"Bearer {token}", "User-Agent": UA}
    since_ts = since_dt.replace(tzinfo=datetime.timezone.utc).timestamp()
    limiter = RateLimiter(90, 60.0)
    posts: List[dict] = []

    def listing(path, params, max_pages=10):
        after = None
        for _ in range(max_pages):
            q = dict(params, limit=100, raw_json=1, **({"after": after} if after else {}))
            js = get_json(f"https://oauth.reddit.com{path}", q, headers=headers, limiter=limiter)
            children = [c["data"] for c in js.get("data", {}).get("children", [])]
            posts.extend(children)
            after = js.get("data", {}).get("after")
            if not after or not children or children[-1].get("created_utc", 0) < since_ts:
                break

    try:
        for domain in ("arxiv.org", "alphaxiv.org", "huggingface.co"):
            listing("/search", {"q": f"site:{domain}", "sort": "new", "t": "week", "type": "link"})
        for sub in SUBREDDITS:
            listing(f"/r/{sub}/new", {})
    except Exception as ex:
        print(f"[reddit] fetch failed, continuing with what we have: {ex}")

    agg = aggregate_reddit_posts([p for p in posts if p.get("created_utc", 0) >= since_ts])
    print(f"[reddit] {len(posts)} posts scanned, {len(agg)} arXiv ids")
    return agg


# -------- Bluesky (bulk search, optional) --------
def _bsky_post_ids(post: dict) -> set:
    rec = post.get("record", {}) or {}
    uris = [f.get("uri") for fc in rec.get("facets", []) or [] for f in fc.get("features", []) or []]
    emb = rec.get("embed", {}) or {}
    uris.append((emb.get("external") or {}).get("uri"))
    uris.append(((emb.get("media") or {}).get("external") or {}).get("uri"))
    return extract_ids(rec.get("text"), *uris)


def aggregate_bsky_posts(posts: List[dict]) -> Dict[str, Dict[str, Any]]:
    agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"engagement": 0, "posts": 0})
    seen = set()
    for p in posts:
        if p.get("uri") in seen:
            continue
        seen.add(p.get("uri"))
        eng = sum(p.get(k) or 0 for k in ("likeCount", "repostCount", "quoteCount", "replyCount"))
        for pid in _bsky_post_ids(p):
            agg[pid]["engagement"] += eng
            agg[pid]["posts"] += 1
    return dict(agg)


def fetch_bsky(since_dt: datetime.datetime) -> Dict[str, Dict[str, Any]]:
    handle, pw = os.getenv("BSKY_HANDLE", ""), os.getenv("BSKY_APP_PASSWORD", "")
    if not (handle and pw):
        print("[bsky] no credentials, skipping (public search now requires auth)")
        return {}
    try:
        r = SESSION.post("https://bsky.social/xrpc/com.atproto.server.createSession",
                         json={"identifier": handle, "password": pw}, timeout=20)
        r.raise_for_status()
        headers = {"Authorization": f"Bearer {r.json()['accessJwt']}"}
        posts: List[dict] = []
        since = since_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        for q in ("arxiv.org", "alphaxiv.org", "huggingface.co/papers"):
            cursor = None
            for _ in range(int(os.getenv("BSKY_MAX_PAGES", "30"))):
                params = {"q": q, "sort": "latest", "since": since, "limit": 100}
                if cursor:
                    params["cursor"] = cursor
                js = get_json("https://bsky.social/xrpc/app.bsky.feed.searchPosts", params, headers=headers)
                posts.extend(js.get("posts", []))
                cursor = js.get("cursor")
                if not cursor or not js.get("posts"):
                    break
                time.sleep(0.3)
    except Exception as ex:
        print(f"[bsky] fetch failed: {ex}")
        return {}
    agg = aggregate_bsky_posts(posts)
    print(f"[bsky] {len(posts)} posts scanned, {len(agg)} arXiv ids")
    return agg


# -------- Hugging Face (per paper, one call) --------
_hf_limiter = RateLimiter(HF_MAX_PER_5MIN, 300.0)


def fetch_hf(pid: str) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else None
    js = get_json(f"https://huggingface.co/api/papers/{pid}", headers=headers,
                  limiter=_hf_limiter, ok404=True) or {}
    return {
        "upvotes": js.get("upvotes") or 0,
        "on_daily": bool(js.get("submittedOnDailyAt")),
        "models": js.get("numTotalModels") or 0,
        "datasets": js.get("numTotalDatasets") or 0,
        "spaces": js.get("numTotalSpaces") or 0,
        "gh_stars": js.get("githubStars") or 0,
        "github_repo": js.get("githubRepo"),
    }


# -------- Scoring --------
def score(sig: Dict[str, Any]) -> float:
    raw = {
        "hf_upvotes": sig["hf_upvotes"],
        "hn": max(0, sig["hn_points"] - sig["hn_stories"]) + sig["hn_comments"],  # each submission starts at 1 point
        "reddit": sig["reddit_score"] + sig["reddit_comments"],
        "bsky": sig["bsky_engagement"],
        "hf_repos": min(HF_REPOS_CAP, sig["hf_models"] + sig["hf_datasets"] + sig["hf_spaces"]),
        "gh_stars": sig["gh_stars"],
    }
    return sum(WEIGHTS[k] * math.log1p(max(0, v) / SCALES[k]) for k, v in raw.items())


def build():
    since = days_ago(DAYS_BACK)
    print(f"[info] window: papers submitted since {since:%Y-%m-%d %H:%M} UTC, categories {CATEGORIES}")

    papers = fetch_papers(since)
    print(f"[arxiv] {len(papers)} papers in window")

    # Bulk social sources in parallel with each other.
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = {name: pool.submit(fn, since) for name, fn in
                (("hn", fetch_hn), ("reddit", fetch_reddit), ("bsky", fetch_bsky))}
        social = {}
        for name, f in futs.items():
            try:
                social[name] = f.result()
            except Exception as ex:
                print(f"[{name}] failed, scoring without it: {ex}")
                social[name] = {}

    # Per-paper HF lookups (rate-limited).
    hf: Dict[str, Dict[str, Any]] = {}
    failed = 0
    with ThreadPoolExecutor(max_workers=HF_WORKERS) as pool:
        futs = {pool.submit(fetch_hf, p["id"]): p["id"] for p in papers}
        for f in tqdm(as_completed(futs), total=len(futs), desc="HF lookups", unit="paper", mininterval=10):
            try:
                hf[futs[f]] = f.result()
            except Exception as ex:
                failed += 1
                tqdm.write(f"[hf] {futs[f]} failed: {ex}")
    if papers and failed > len(papers) // 2:
        raise SystemExit(f"[fatal] HF lookups failed for {failed}/{len(papers)} papers; not writing {OUT_PATH}")

    rows = []
    for p in papers:
        h = hf.get(p["id"], {})
        hn = social["hn"].get(p["id"], {})
        rd = social["reddit"].get(p["id"], {})
        bs = social["bsky"].get(p["id"], {})
        sig = {
            "hf_upvotes": h.get("upvotes", 0),
            "hf_models": h.get("models", 0),
            "hf_datasets": h.get("datasets", 0),
            "hf_spaces": h.get("spaces", 0),
            "gh_stars": h.get("gh_stars", 0),
            "hn_points": hn.get("points", 0),
            "hn_comments": hn.get("comments", 0),
            "hn_stories": hn.get("stories", 0),
            "hn_mentions": hn.get("mentions", 0),
            "reddit_score": rd.get("score", 0),
            "reddit_comments": rd.get("comments", 0),
            "reddit_posts": rd.get("posts", 0),
            "bsky_engagement": bs.get("engagement", 0),
            "bsky_posts": bs.get("posts", 0),
        }
        links = {k: v for k, v in {
            "hf": f"https://huggingface.co/papers/{p['id']}" if h.get("on_daily") else None,
            "hn": hn.get("top_story"),
            "reddit": rd.get("top_post"),
            "github": h.get("github_repo"),
        }.items() if v}
        rows.append({**p, "signals": sig, "links": links, "score": round(score(sig), 4)})

    rows.sort(key=lambda x: x["score"], reverse=True)
    top = rows[:TOP_N]

    sources = {"hf": True, "hn": bool(social["hn"]), "reddit": bool(social["reddit"]), "bsky": bool(social["bsky"])}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "generated_utc": utc_now().isoformat() + "Z",
            "window_days": DAYS_BACK,
            "categories": CATEGORIES,
            "top_n": TOP_N,
            "candidates": len(papers),
            "sources": sources,
            "weights": WEIGHTS,
            "scales": SCALES,
            "papers": top,
        }, f, indent=2)
    if os.getenv("ALL_OUT_PATH"):  # every scored paper, for offline weight tuning
        with open(os.environ["ALL_OUT_PATH"], "w", encoding="utf-8") as f:
            json.dump(rows, f)
    print(f"[done] wrote {OUT_PATH}: top {len(top)} of {len(papers)}; sources {sources}")


if __name__ == "__main__":
    build()
