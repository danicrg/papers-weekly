# ML Papers Weekly (free signals)

Ranks arXiv ML papers (cs.LG, cs.AI, stat.ML) from the last 7 days by free community signals. Updated daily by a GitHub Action and served with GitHub Pages.

## Signals

| Signal | Source | Fetch | Weight |
|---|---|---|---|
| Daily Papers upvotes | Hugging Face `/api/papers/{id}` | 1 call per paper | 1.0 |
| Points + comments | Hacker News (Algolia), stories linking arxiv/alphaxiv/HF papers | bulk, a few calls | 1.0 |
| Score + comments | Reddit OAuth: site search + ML subreddits | bulk, optional | 0.8 |
| Likes + reposts + quotes + replies | Bluesky search | bulk, optional | 0.8 |
| Models + datasets + Spaces citing the paper (capped at 10) | Hugging Face, same call | | 0.5 |
| GitHub stars of the linked repo | Hugging Face, same call | | 0.3 |

`score = Σ weight × log1p(signal / scale)`. The scale is the count at which a signal starts to matter (5 HF upvotes, 10 HN points, 50 stars...), so near-zero noise adds almost nothing. Weights and scales live in `WEIGHTS` and `SCALES` in `scripts/build_weekly.py`. Social posts are fetched in bulk for the whole window and joined to papers by arXiv id, so adding a source costs a handful of requests, not one per paper.

## Secrets (all optional)

Set in Settings → Secrets and variables → Actions. Missing secrets just turn that source off.

- `HF_TOKEN`: free read token from https://huggingface.co/settings/tokens. Doubles the HF rate limit (500 → 1000 requests per 5 min), roughly halving the run.
- `REDDIT_CLIENT_ID`, `REDDIT_SECRET`: a "script" app at https://www.reddit.com/prefs/apps. Since Nov 2025 new apps need manual approval under Reddit's [Responsible Builder Policy](https://support.reddithelp.com/hc/en-us/articles/42728983564564-Responsible-Builder-Policy); unauthenticated JSON is blocked (403).
- `BSKY_HANDLE`, `BSKY_APP_PASSWORD`: an app password from Bluesky Settings → App passwords (the public search API now requires auth).

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
DAYS_BACK=7 TOP_N=50 python scripts/build_weekly.py   # reads the secrets above from env or .env
```
