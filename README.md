# AI Checker & Text Humanizer: Backend (FastAPI)

This is the API behind the AI Checker, Text Humanizer and Plagiarism Checker. Usage and visitor analytics go to **MongoDB** and never include user text or raw IP addresses.

Frontend: [humanize-ai-checker-frontend](https://github.com/Aadi100/humanize-ai-checker-frontend)

## Features
- **AI pattern checker** (`POST /api/check`) scores text using sentence-length variation, AI cliché detection, vocabulary diversity and repeated sentence openings. It can also blend in an optional local neural detector ("Deep Scan").
- **Humanizer** (`POST /api/humanize`) has three rewrite modes:
  1. **Fast Polish**: offline phrasing cleanup and rhythm variation that always gives the same output for the same input.
  2. **Smart AI**: tone-aware cloud rewriting through DeepSeek. The API key stays on the server.
  3. **Offline AI**: paraphrasing with a local seq2seq model. Needs the optional ML packages.
- **Plagiarism & similarity checker** (`POST /api/plagiarism`) compares an essay against up to 3 reference texts and/or the web. Each sentence is matched with word 3-gram containment plus in-order word coverage, so it flags **exact**, **near-exact** and **partial** matches and names the source. Web search uses the Brave Search API: it searches the essay's most distinctive sentences as exact phrases and compares every sentence against the returned snippets. Essays and references are never stored.
- **Analytics** (`POST /api/visit`, `GET /api/stats`, which needs an admin token) count visits, unique visitors via salted daily IP hashes, checks, rewrites and plagiarism checks.
- **Security** covers server-side-only credentials (`SecretStr`), strict CORS and security headers, per-IP sliding-window rate limits, proxy-aware client IPs, regex patterns protected against ReDoS, and stripping of control characters from input.

## Quick Start
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --port 8000
```

### Configuration (`.env`)
| Variable | Purpose |
|---|---|
| `MONGODB_URI`, `MONGODB_DB_NAME` | Local MongoDB by default. Use a `mongodb+srv://...` URI for Atlas. |
| `ADMIN_STATS_TOKEN` | Enables `GET /api/stats` (send it in the `X-Admin-Token` header). |
| `ANALYTICS_SALT` | Salt for visitor hashes. If empty, one is generated once and stored in MongoDB (`app_meta`). |
| `DEEPSEEK_API_KEY` | Enables **Smart AI** mode. |
| `BRAVE_SEARCH_API_KEY` | Enables **web search** in the plagiarism checker. `PLAGIARISM_MAX_WEB_QUERIES` caps searches per check (default 8). |
| `TRUSTED_PROXY_COUNT` | Number of reverse proxies in front of the API (0 = connect directly). |
| `CORS_ORIGINS` | Comma-separated list of allowed frontend origins. |

Run `pip install -r requirements-ml.txt` to enable **Offline AI** and **Deep Scan**.

Check usage stats:
```powershell
curl -H "X-Admin-Token: YOUR_TOKEN" http://127.0.0.1:8000/api/stats
```

## Tests
```powershell
python -m pytest
```

## Production Deployment
Serve the built frontend and proxy `/api` to uvicorn with a reverse proxy. See [`deploy/nginx.conf.example`](deploy/nginx.conf.example).

* Set `TRUSTED_PROXY_COUNT` to the number of proxies in front of the API: 1 for nginx alone, 2 for Cloudflare plus nginx. Rate limits and visitor counts then use the real client IP from `X-Forwarded-For`. Leave it at `0` when the API is reached directly, so clients can't spoof their IP.
* Set `CORS_ORIGINS` to your public origin.
