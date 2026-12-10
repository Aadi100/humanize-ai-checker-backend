# Shared helpers for setup_vps.sh and update.sh. Not meant to be run on its own.
#
# Everything this app owns is namespaced so it can live beside other apps on the same VPS:
#   code + venv   the folder holding backend/ and frontend/, e.g. /home/ubuntu/humanizer
#                 (runs as that folder's owner; a root-owned folder gets a "humanizer" user)
#   static site   /var/www/humanizer
#   API service   humanizer-api.service   (127.0.0.1:<port>, never public)
#   nginx site    one file named "humanizer", only for this app's domain
# Nothing shared (other nginx sites, system Node.js, firewall, MongoDB) is modified.

# Paths come from where the backend repo was cloned: <APP_DIR>/backend/deploy/common.sh
DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$(dirname "$DEPLOY_DIR")"
APP_DIR="$(dirname "$BACKEND_DIR")"
APP_USER="$(stat -c %U "$APP_DIR")"
if [ "$APP_USER" = "root" ]; then APP_USER="humanizer"; fi
FRONTEND_DIR="$APP_DIR/frontend"
WEB_ROOT="/var/www/humanizer"
ACME_ROOT="/var/www/letsencrypt"
STATE_FILE="$APP_DIR/deploy.env"
SERVICE_NAME="humanizer-api"
PRIVATE_NODE_DIR="$APP_DIR/.node"
HF_CACHE_DIR="$APP_DIR/.hf-cache"   # AI detector model files (about 1.8 GB)
NODE_MIN_MAJOR=20
NODE_PRIVATE_VERSION="v22.12.0"
NODE_BIN_DIR="/usr/bin"   # replaced by select_node

log()  { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mWARNING:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

require_root() {
    [ "$(id -u)" -eq 0 ] || die "Run with sudo: sudo bash $0 $*"
}

as_app() {
    # Run a command as the app user with a usable HOME and the chosen Node.js on PATH.
    sudo -u "$APP_USER" -H env PATH="$NODE_BIN_DIR:/usr/local/bin:/usr/bin:/bin" "$@"
}

# nginx layout: Debian/Ubuntu use sites-available/sites-enabled; others use conf.d.
nginx_site_paths() {
    if [ -d /etc/nginx/sites-enabled ]; then
        NGINX_SITE_FILE="/etc/nginx/sites-available/humanizer"
        NGINX_SITE_LINK="/etc/nginx/sites-enabled/humanizer"
    else
        NGINX_SITE_FILE="/etc/nginx/conf.d/humanizer.conf"
        NGINX_SITE_LINK=""
    fi
}

# Pick the Node.js used for the frontend build. Prefer the system one if it is new enough;
# otherwise use a private copy inside the app folder so the system Node.js (which other apps
# may depend on) is never upgraded or replaced.
select_node() {
    local major=0
    if command -v node >/dev/null 2>&1; then
        major="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)"
    fi
    if [ "$major" -ge "$NODE_MIN_MAJOR" ]; then
        NODE_BIN_DIR="$(dirname "$(command -v node)")"
        log "Using system Node.js $(node -v)"
        return
    fi
    if [ ! -x "$PRIVATE_NODE_DIR/bin/node" ]; then
        local arch
        case "$(uname -m)" in
            x86_64) arch="x64" ;;
            aarch64|arm64) arch="arm64" ;;
            *) die "Unsupported CPU architecture $(uname -m) for the private Node.js download." ;;
        esac
        log "System Node.js is missing or older than $NODE_MIN_MAJOR; installing a private Node.js $NODE_PRIVATE_VERSION in $PRIVATE_NODE_DIR (system Node.js is left alone)"
        local tmp
        tmp="$(mktemp -d)"
        curl -fsSL "https://nodejs.org/dist/$NODE_PRIVATE_VERSION/node-$NODE_PRIVATE_VERSION-linux-$arch.tar.xz" -o "$tmp/node.tar.xz"
        mkdir -p "$PRIVATE_NODE_DIR"
        tar -xJf "$tmp/node.tar.xz" -C "$PRIVATE_NODE_DIR" --strip-components=1
        rm -rf "$tmp"
        chown -R "$APP_USER:$APP_USER" "$PRIVATE_NODE_DIR"
    fi
    NODE_BIN_DIR="$PRIVATE_NODE_DIR/bin"
    log "Using private Node.js $("$NODE_BIN_DIR/node" -v)"
}

load_state() {
    [ -f "$STATE_FILE" ] || die "$STATE_FILE not found. Run deploy/setup_vps.sh first."
    # shellcheck disable=SC1090
    . "$STATE_FILE"
    : "${DOMAIN:?missing in $STATE_FILE}" "${API_PORT:?missing in $STATE_FILE}" "${WITH_WWW:?missing in $STATE_FILE}"
}

server_names() {
    if [ "$WITH_WWW" = "1" ]; then echo "$DOMAIN www.$DOMAIN"; else echo "$DOMAIN"; fi
}

# The AI detector model needs about 3 GB of RAM while running and about 3 GB of disk.
# Only warns: the decision to go ahead is yours, other apps on this server share that RAM.
check_resources() {
    local mem_mb swap_mb avail_mb disk_mb
    mem_mb="$(awk '/^MemTotal:/ {print int($2/1024)}' /proc/meminfo)"
    swap_mb="$(awk '/^SwapTotal:/ {print int($2/1024)}' /proc/meminfo)"
    avail_mb="$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)"
    disk_mb="$(df -Pm "$APP_DIR" | awk 'NR==2 {print $4}')"
    log "Server resources: ${mem_mb} MB RAM (${avail_mb} MB available), ${swap_mb} MB swap, ${disk_mb} MB free disk"
    if [ "$mem_mb" -lt 3500 ]; then
        warn "This server has less than 3.5 GB of RAM. The AI detector model needs about 3 GB; it may be slow or be stopped by its memory limit."
    elif [ "$avail_mb" -lt 2500 ]; then
        warn "Only ${avail_mb} MB of RAM is free right now. The AI detector needs about 3 GB; the other apps on this server may be squeezed."
    fi
    if [ "$disk_mb" -lt 4000 ]; then
        warn "Less than 4 GB of free disk. PyTorch and the detector model need about 3 GB."
    fi
}

# Bring an older backend .env up to date without touching your keys: the old default detector
# (roberta-base-openai-detector, GPT-2 era) is replaced by the current model; unused keys go.
migrate_backend_env() {
    local env="$BACKEND_DIR/.env"
    [ -f "$env" ] || return 0
    if grep -qE '^HF_DETECTOR_MODEL=(roberta-base-openai-detector)?[[:space:]]*$' "$env"; then
        log "Updating HF_DETECTOR_MODEL in $env to desklib/ai-text-detector-v1.01"
        sed -i 's|^HF_DETECTOR_MODEL=.*|HF_DETECTOR_MODEL=desklib/ai-text-detector-v1.01|' "$env"
    fi
    sed -i '/^HF_HUMANIZER_MODEL=/d' "$env"
    # The plagiarism checker now searches in rounds and reads full pages; the old default cap of 8 is too low.
    if grep -qE '^PLAGIARISM_MAX_WEB_QUERIES=8[[:space:]]*$' "$env"; then
        log "Raising PLAGIARISM_MAX_WEB_QUERIES in $env from the old default 8 to 16"
        sed -i 's|^PLAGIARISM_MAX_WEB_QUERIES=8[[:space:]]*$|PLAGIARISM_MAX_WEB_QUERIES=16|' "$env"
    fi
    if ! grep -qE '^DEEPSEEK_API_KEY=.+' "$env"; then
        warn "DEEPSEEK_API_KEY is empty in $env: the humanizer stays off until you add it."
    fi
}

# Python venv + dependencies (isolated from the system Python and other apps' venvs).
install_backend_deps() {
    if [ ! -x "$BACKEND_DIR/.venv/bin/python" ]; then
        log "Creating Python virtualenv"
        as_app python3 -m venv "$BACKEND_DIR/.venv"
    fi
    log "Installing backend dependencies"
    as_app "$BACKEND_DIR/.venv/bin/pip" install --quiet --upgrade pip
    # CPU-only PyTorch (about 200 MB) instead of the default CUDA build (several GB).
    as_app "$BACKEND_DIR/.venv/bin/pip" install --quiet torch --index-url https://download.pytorch.org/whl/cpu
    as_app "$BACKEND_DIR/.venv/bin/pip" install --quiet -r "$BACKEND_DIR/requirements.txt"
    log "Downloading the AI detector model into $HF_CACHE_DIR (first time: about 1.8 GB)"
    mkdir -p "$HF_CACHE_DIR"
    chown "$APP_USER:$APP_USER" "$HF_CACHE_DIR"
    as_app bash -c "cd '$BACKEND_DIR' && HF_HOME='$HF_CACHE_DIR' .venv/bin/python deploy/fetch_model.py" \
        || die "Could not download the AI detector model (see above). Check HF_DETECTOR_MODEL in $BACKEND_DIR/.env and the network."
}

# Build the prerendered site, then swap it into place. The live site keeps being served
# until the new build has fully succeeded.
build_and_publish_frontend() {
    log "Building frontend for https://$DOMAIN"
    # frontend/.env holds your own settings (owner name, contact email, AdSense ID) and is never
    # overwritten; .env.production.local pins the site URL to this server's domain.
    if [ ! -f "$FRONTEND_DIR/.env" ] && [ -f "$FRONTEND_DIR/.env.example" ]; then
        grep -v '^VITE_SITE_URL=' "$FRONTEND_DIR/.env.example" > "$FRONTEND_DIR/.env"
        chown "$APP_USER:$APP_USER" "$FRONTEND_DIR/.env"
    fi
    printf 'VITE_SITE_URL=https://%s\n' "$DOMAIN" > "$FRONTEND_DIR/.env.production.local"
    chown "$APP_USER:$APP_USER" "$FRONTEND_DIR/.env.production.local"
    as_app bash -c "cd '$FRONTEND_DIR' && npm ci --no-audit --no-fund --loglevel=error && npm run build"

    [ -f "$FRONTEND_DIR/dist/index.html" ] || die "Frontend build produced no dist/index.html"
    grep -q "https://$DOMAIN" "$FRONTEND_DIR/dist/sitemap.xml" 2>/dev/null \
        || die "dist/sitemap.xml does not mention https://$DOMAIN; check VITE_SITE_URL"

    log "Publishing frontend to $WEB_ROOT"
    rm -rf "$WEB_ROOT.new" "$WEB_ROOT.old"
    mkdir -p "$WEB_ROOT.new"
    cp -a "$FRONTEND_DIR/dist/." "$WEB_ROOT.new/"
    chown -R root:root "$WEB_ROOT.new"
    chmod -R a+rX "$WEB_ROOT.new"
    if [ -d "$WEB_ROOT" ]; then mv "$WEB_ROOT" "$WEB_ROOT.old"; fi
    mv "$WEB_ROOT.new" "$WEB_ROOT"
    rm -rf "$WEB_ROOT.old"
}

install_service() {
    log "Installing $SERVICE_NAME.service (127.0.0.1:$API_PORT)"
    local protect_home="yes"
    case "$APP_DIR" in /home/*|/root/*) protect_home="read-only" ;; esac
    sed -e "s|__API_PORT__|$API_PORT|g" \
        -e "s|__PROTECT_HOME__|$protect_home|g" \
        -e "s|__APP_USER__|$APP_USER|g" \
        -e "s|__BACKEND_DIR__|$BACKEND_DIR|g" \
        -e "s|__HF_CACHE_DIR__|$HF_CACHE_DIR|g" \
        "$BACKEND_DIR/deploy/humanizer-api.service" > "/etc/systemd/system/$SERVICE_NAME.service"
    local unfilled
    unfilled="$(grep -v '^#' "/etc/systemd/system/$SERVICE_NAME.service" | grep -o '__[A-Z_]*__' | sort -u | tr '\n' ' ' || true)"
    [ -z "$unfilled" ] || die "Unfilled placeholder in $SERVICE_NAME.service: $unfilled"
    systemctl daemon-reload
    systemctl enable --quiet "$SERVICE_NAME"
}

restart_service_and_check() {
    log "Restarting $SERVICE_NAME"
    systemctl restart "$SERVICE_NAME"
    local i
    for i in $(seq 1 30); do
        if curl -fsS "http://127.0.0.1:$API_PORT/api/health" >/dev/null 2>&1; then
            log "API is healthy on 127.0.0.1:$API_PORT"
            return
        fi
        sleep 1
    done
    journalctl -u "$SERVICE_NAME" -n 40 --no-pager >&2 || true
    die "API did not become healthy. Logs are above (full logs: journalctl -u $SERVICE_NAME)."
}

# Install an nginx config, test it, and roll back if the test fails, so a mistake here can
# never take the other sites on this server down.
apply_nginx_config() {
    local rendered="$1"
    local backup=""
    if [ -f "$NGINX_SITE_FILE" ]; then
        backup="$(mktemp)"
        cp -a "$NGINX_SITE_FILE" "$backup"
    fi
    cp "$rendered" "$NGINX_SITE_FILE"
    if [ -n "$NGINX_SITE_LINK" ] && [ ! -e "$NGINX_SITE_LINK" ]; then
        ln -s "$NGINX_SITE_FILE" "$NGINX_SITE_LINK"
    fi
    if ! nginx -t >/dev/null 2>&1; then
        nginx -t || true
        if [ -n "$backup" ]; then
            cp -a "$backup" "$NGINX_SITE_FILE"
        else
            rm -f "$NGINX_SITE_FILE"
            [ -n "$NGINX_SITE_LINK" ] && rm -f "$NGINX_SITE_LINK"
        fi
        die "nginx rejected the new config; the previous config was restored and nothing was reloaded."
    fi
    [ -n "$backup" ] && rm -f "$backup"
    systemctl reload nginx
}

# Render deploy/nginx.conf for this server: domain, port, www on/off, IPv6 on/off and the
# http2 syntax the installed nginx understands (http2 directive needs nginx >= 1.25.1).
render_full_nginx_config() {
    local out="$1"
    local version http2_listen="" http2_directive="http2 on;"
    version="$(nginx -v 2>&1 | sed -n 's|.*nginx/\([0-9.]*\).*|\1|p')"
    if [ -n "$version" ] && [ "$(printf '%s\n%s\n' "1.25.1" "$version" | sort -V | head -n1)" != "1.25.1" ]; then
        http2_listen=" http2"
        http2_directive=""
    fi
    sed -e "s|__DOMAIN__|$DOMAIN|g" \
        -e "s|__SERVER_NAMES__|$(server_names)|g" \
        -e "s|__API_PORT__|$API_PORT|g" \
        -e "s|__WEB_ROOT__|$WEB_ROOT|g" \
        -e "s|__ACME_ROOT__|$ACME_ROOT|g" \
        -e "s|__HTTP2_LISTEN__|$http2_listen|g" \
        -e "s|__HTTP2_DIRECTIVE__|$http2_directive|g" \
        "$BACKEND_DIR/deploy/nginx.conf" > "$out"
    if [ "$WITH_WWW" != "1" ]; then
        sed -i '/#WWW_START/,/#WWW_END/d' "$out"
    fi
    if [ ! -f /proc/net/if_inet6 ]; then
        sed -i '/listen \[::\]/d' "$out"
    fi
}
