# AI Checker & Text Humanizer: Backend (FastAPI)

This is the API behind the AI Checker, Text Humanizer and Plagiarism Checker. Usage and visitor analytics go to **MongoDB** and never include user text or raw IP addresses.

Frontend: [humanize-ai-checker-frontend](https://github.com/Aadi100/humanize-ai-checker-frontend)

## Features
- **AI checker** (`POST /api/check`) scores text with a neural classifier running on the server: [desklib/ai-text-detector-v1.01](https://huggingface.co/desklib/ai-text-detector-v1.01) (DeBERTa-v3-large, MIT licence, trained on the RAID benchmark). Long texts are scored in chunks of up to 600 tokens, combined by length; passages of 45+ words are scored separately for the sentence highlighting. Burstiness, sentence length and vocabulary variety are returned as descriptive statistics only. The model loads in the background at startup; until it is ready the endpoint answers 503 with `Retry-After`, and `GET /api/capabilities` reports `detector: "loading"`. The detector remembers scores by text hash (never the text), so checking the same text twice is instant.
- **Humanizer** (`POST /api/humanize`) rewrites text with an AI language-model API in the chosen tone (natural, casual, professional, academic) and strength (light, medium, strong), then scores the original and the rewrite with the detector. The API key stays on the server. Three versions are written in parallel in different voices and scored as they arrive; the best one wins (a version that is clearly good ends the wait early), and flagged passages are polished if it still reads as AI.
- **Live progress**: `POST /api/check/stream` and `POST /api/humanize/stream` do the same work as the endpoints above but answer with newline-delimited JSON: `progress` events as the work advances, then one `result` (the same body) or `error` line. The page uses them for its step-by-step loader. nginx must not buffer them (the responses send `X-Accel-Buffering: no`).
- **Plagiarism & similarity checker** (`POST /api/plagiarism`) compares an essay against up to 3 reference texts and/or the web. Each sentence is matched with word 3-gram containment plus in-order word coverage, so it flags **exact**, **near-exact** and **partial** matches and names the source. Web search uses the Tavily Search API: it searches the essay's sentences as quoted phrases (falling back to a keyword search for reworded copying), in rounds that focus on the sentences still unmatched, and compares every sentence against the full text of each page found. Essays and references are never stored.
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
| `DEEPSEEK_API_KEY` | Enables the **humanizer** (required for rewrites). `DEEPSEEK_MODEL` defaults to `deepseek-chat`. |
| `HF_DETECTOR_MODEL`, `HF_DETECTOR_REVISION` | Hugging Face detector model and optional pinned commit. `DETECTOR_THREADS` (0 = half the cores) sets CPU threads. |
| `HUMANIZE_DAILY_TOKEN_CAP` | Most rewriting-API tokens the humanizer may use per UTC day (default 5,000,000; `0` = off). Counted in memory, so a restart resets it. Each IP is also limited to 6 rewrites a minute and 40 an hour. |
| `TAVILY_API_KEY` | Enables **web search** in the plagiarism checker (key from tavily.com, starts with `tvly-`). `PLAGIARISM_MAX_WEB_QUERIES` caps searches per check (default 16, 1 credit each; the full text of every page found is compared against every sentence). |
| `TRUSTED_PROXY_COUNT` | Number of reverse proxies in front of the API (0 = connect directly). |
| `CORS_ORIGINS` | Comma-separated list of allowed frontend origins. |

The detector needs about 3 GB of RAM and downloads about 1.8 GB of model files on first start (or run `python deploy/fetch_model.py` beforehand). On a machine without a GPU, install the CPU build of PyTorch first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Check usage stats:
```powershell
curl -H "X-Admin-Token: YOUR_TOKEN" http://127.0.0.1:8000/api/stats
```

## Tests
```powershell
python -m pytest                     # unit tests use a stand-in for the model
$env:RUN_MODEL_TESTS = "1"; python -m pytest tests/test_detector_samples.py -s   # real model accuracy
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

## Regression benchmark

`benchmarks/run.py` scores a fixed set of texts so you can tell whether a change to the prompts, the detector or the ranking made things better or worse. Run it from `backend/` with the virtual environment active.

```bash
python -m benchmarks.run --detector-only --save   # no API key needed: does the detector still separate AI from human text?
python -m benchmarks.run --save                   # also humanizes every AI text (spends rewriting-API tokens)
python -m benchmarks.run --combos natural:medium,academic:strong --limit 10
python -m benchmarks.run --baseline benchmarks/results/baseline.json   # exit code 1 on a regression
```

- Texts: the labelled samples in `tests/data/detector_samples.py` plus any `*.txt` in `benchmarks/private/` (git-ignored). Name your own files `ai_*.txt` or `human_*.txt`; 20-30 of your own essays, emails, stories and technical pieces make the best test set.
- Results go to `benchmarks/results/` (git-ignored). Copy a good run to `baseline.json` to compare against.
- A run fails the comparison when the median humanized score rises by more than 5 points, the share of texts under 30% falls by more than 10 points, or the detector's AI-flagged / human-passed rate falls by more than 5 points.

Current detector baseline (bundled samples): flags 14/14 AI texts and passes 15/18 human texts; the three it flags are Dickens, a news article and Lincoln's Gettysburg Address (formal, widely published writing is its known weak spot).

A second detector (`Hello-SimpleAI/chatgpt-detector-roberta`) was tested on the same samples and not adopted: alone it flagged only 9/14 AI texts, and averaged with the main model it fixed one human text out of 18, which is within noise, for about 0.5 GB more RAM.
