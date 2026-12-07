# AI Checker & Text Humanizer: Backend (FastAPI)

This is the API behind the AI Checker, Text Humanizer and Plagiarism Checker. Usage and visitor analytics go to **MongoDB** and never include user text or raw IP addresses.

Frontend: [humanize-ai-checker-frontend](https://github.com/Aadi100/humanize-ai-checker-frontend)

## Features
- **AI pattern checker** (`POST /api/check`) scores text using sentence-length variation, AI cliché detection, vocabulary diversity and repeated sentence openings. It can also blend in an optional local neural detector ("Deep Scan").
- **Humanizer** (`POST /api/humanize`) has three rewrite modes:
  1. **Fast Polish**: offline phrasing cleanup and rhythm variation that always gives the same output for the same input.
  2. **Smart AI**: tone-aware cloud rewriting through DeepSeek. The API key stays on the server.
  3. **Offline AI**: paraphrasing with a local seq2seq model. Needs the optional ML packages.
- **Plagiarism & similarity checker** (`POST /api/plagiarism`) compares an essay against up to 3 reference texts and/or the web. Each sentence is matched with word 3-gram containment plus in-order word coverage, so it flags **exact**, **near-exact** and **partial** matches and names the source. Web search uses the Tavily Search API with exact-phrase matching: it searches the essay's most distinctive sentences as quoted phrases and compares every sentence against the returned page excerpts. Essays and references are never stored.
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
| `TAVILY_API_KEY` | Enables **web search** in the plagiarism checker (key from tavily.com, starts with `tvly-`). `PLAGIARISM_MAX_WEB_QUERIES` caps searches per check (default 8, 1 credit each). |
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
The `deploy/` folder installs the app on an Ubuntu/Debian VPS that already runs nginx. It can share the server with other apps: it has its own user, folders, service, nginx site and localhost port, and it never edits other sites or upgrades shared packages.

```bash
mkdir -p ~/humanizer && git clone https://github.com/Aadi100/humanize-ai-checker-backend.git ~/humanizer/backend
sudo bash ~/humanizer/backend/deploy/setup_vps.sh --domain tools.example.com# first install
sudo bash ~/humanizer/backend/deploy/update.sh                                 # every update
```

| File | Purpose |
|---|---|
| `setup_vps.sh` | First install: checks for port and domain clashes, runs as the owner of the app folder, sets up the venv, builds the frontend, gets a Let's Encrypt certificate and adds the nginx site. Safe to re-run. |
| `update.sh` | Pulls both repos, rebuilds, restarts the API and re-applies the templates. The live site keeps working if the build fails. |
| `common.sh` | Shared helpers. |
| `humanizer-api.service` | systemd template for uvicorn on `127.0.0.1:8010`, with a 1 GB memory cap. |
| `nginx.conf` | nginx site template. Every change is tested with `nginx -t` and rolled back if it fails. |

API keys (`MONGODB_URI`, `DEEPSEEK_API_KEY`, `TAVILY_API_KEY`) go in `~/humanizer/backend/.env`. After editing it, run `sudo systemctl restart humanizer-api`.

### Shared analytics database

One MongoDB database can hold the usage records of all your websites. Every site uses the same `MONGODB_DB_NAME` and its own `SITE_ID`, so each site's stats stay separate:

| Collection | Contents |
|---|---|
| `usage_events` | One document per event: `site`, `event_type`, `visitor_hash`, `created_at` (UTC date), plus optional `mode`, `tone`, `strength`, `word_count`, `before_score`, `after_score`. No user text and no raw IP addresses. |
| `app_meta` | `{_id: "visitor_salt:<site>"}`: each site's salt for daily visitor hashes, used when `ANALYTICS_SALT` is empty. |

This app writes `event_type` values `visit`, `check`, `humanize` and `plagiarism`. Other sites can add their own event types. Indexes start with `site`, so each site's queries only read that site's events. `GET /api/stats` (with the `X-Admin-Token` header) returns this site's numbers only.

* Set `TRUSTED_PROXY_COUNT` to the number of proxies in front of the API: 1 for nginx alone, 2 for Cloudflare plus nginx. Rate limits and visitor counts then use the real client IP from `X-Forwarded-For`. Leave it at `0` when the API is reached directly, so clients can't spoof their IP.
* Set `CORS_ORIGINS` to your public origin.
