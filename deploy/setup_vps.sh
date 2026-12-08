#!/usr/bin/env bash
# First-time install of Humanizer AI Checker on a VPS that may already run other apps.
#
#   mkdir -p ~/humanizer && git clone https://github.com/Aadi100/humanize-ai-checker-backend.git ~/humanizer/backend
#   sudo bash ~/humanizer/backend/deploy/setup_vps.sh --domain tools.example.com
#
# The folder holding backend/ (here ~/humanizer) is the app folder: the frontend is cloned
# next to it and the API runs as that folder's owner.
#
# Options:
#   --domain NAME    public domain or subdomain for this app (required; DNS must point here)
#   --www            also serve www.NAME (redirects to NAME). Only for apex domains.
#   --port N         localhost port for the API (default: 8010; must be free)
#   --email ADDR     Let's Encrypt expiry-notice email (optional if certbot is already registered)
#   --site-id ID     name this site's records carry in the shared analytics database (default: humanizer)
#
# Safe to re-run: it skips what is already done and never touches other apps' nginx sites,
# services, system Node.js, firewall or databases. See deploy/common.sh for what it owns.
set -Eeuo pipefail

main() {
    local script_dir
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # shellcheck source=deploy/common.sh
    . "$script_dir/common.sh"

    DOMAIN=""
    WITH_WWW=0
    API_PORT=8010
    EMAIL=""
    SITE_ID="humanizer"
    FRONTEND_REPO="https://github.com/Aadi100/humanize-ai-checker-frontend.git"

    while [ $# -gt 0 ]; do
        case "$1" in
            --domain) DOMAIN="${2:-}"; shift 2 ;;
            --www) WITH_WWW=1; shift ;;
            --port) API_PORT="${2:-}"; shift 2 ;;
            --email) EMAIL="${2:-}"; shift 2 ;;
            --site-id) SITE_ID="${2:-}"; shift 2 ;;
            -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
            *) die "Unknown option: $1 (see --help)" ;;
        esac
    done

    require_root
    [ -n "$DOMAIN" ] || die "--domain is required, e.g. --domain tools.example.com"
    [[ "$DOMAIN" =~ ^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$ ]] || die "Invalid domain: $DOMAIN"
    DOMAIN="${DOMAIN,,}"
    [[ "$API_PORT" =~ ^[0-9]+$ ]] && [ "$API_PORT" -ge 1024 ] && [ "$API_PORT" -le 65535 ] \
        || die "--port must be a number between 1024 and 65535"
    [[ "$SITE_ID" =~ ^[a-z0-9][a-z0-9_-]{0,39}$ ]] || die "--site-id must be lowercase letters, digits, - or _"
    [ "$(basename "$BACKEND_DIR")" = "backend" ] \
        || die "Clone the backend repo into a folder named backend, e.g. ~/humanizer/backend"
    local user_home
    user_home="$(getent passwd "$APP_USER" | cut -d: -f6 || true)"
    case "$APP_DIR" in
        /|/home|/opt|/root|/srv|/var|/usr|"$user_home")
            die "Put the code in its own folder, e.g. ~/humanizer/backend (not directly in $APP_DIR)." ;;
    esac
    log "App folder: $APP_DIR (runs as user $APP_USER)"

    preflight
    install_packages
    create_app_user
    fetch_frontend
    select_node
    write_state
    check_resources
    install_backend_deps
    write_backend_env
    install_service
    restart_service_and_check
    build_and_publish_frontend
    setup_nginx_and_https
    final_check
}

preflight() {
    log "Checking that this install won't collide with the other apps on this server"

    command -v nginx >/dev/null 2>&1 || die "nginx is not installed. This script adds a site to an existing nginx; it does not install a web server over your other apps."
    if command -v ss >/dev/null 2>&1; then
        local owner
        owner="$(ss -ltnpH "sport = :80" 2>/dev/null | grep -o 'users:(("[^"]*' | head -n1 | cut -d'"' -f2 || true)"
        if [ -n "$owner" ] && [ "$owner" != "nginx" ]; then
            die "Port 80 is served by '$owner', not nginx. Point that proxy at this app manually instead."
        fi
        if ss -ltnH "sport = :$API_PORT" | grep -q .; then
            if ! systemctl is-active --quiet "$SERVICE_NAME"; then
                die "Port $API_PORT is already used by another program. Re-run with --port <free port>, e.g. --port 8011."
            fi
        fi
    fi

    # Refuse if another nginx site already answers for this domain.
    nginx_site_paths
    local clash
    clash="$(grep -RlsE "server_name[^;]*[[:space:]]($(printf '%s' "$DOMAIN" | sed 's/\./\\./g'))([[:space:]]|;)" \
        /etc/nginx/sites-enabled /etc/nginx/conf.d 2>/dev/null \
        | while read -r f; do [ "$(readlink -f "$f")" = "$(readlink -f "$NGINX_SITE_FILE")" ] || echo "$f"; done || true)"
    [ -z "$clash" ] || die "$DOMAIN is already used by: $clash. Pick another (sub)domain."

    if [ -d "$WEB_ROOT" ] && [ ! -f "$STATE_FILE" ]; then
        die "$WEB_ROOT already exists but wasn't created by this script. Move it or change WEB_ROOT."
    fi

    if command -v getent >/dev/null 2>&1 && ! getent hosts "$DOMAIN" >/dev/null; then
        warn "$DOMAIN does not resolve yet. Add a DNS A record pointing to this server, or HTTPS setup will fail."
    fi
}

install_packages() {
    # Only install what's missing. Already-installed packages are not upgraded, so the other
    # apps' versions stay exactly as they are.
    local wanted=(git curl ca-certificates xz-utils python3 python3-venv python3-pip certbot) missing=()
    local p
    for p in "${wanted[@]}"; do
        dpkg -s "$p" >/dev/null 2>&1 || missing+=("$p")
    done
    if [ ${#missing[@]} -gt 0 ]; then
        log "Installing missing packages: ${missing[*]}"
        apt-get update -qq
        DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-upgrade "${missing[@]}"
    else
        log "All required system packages are already installed"
    fi
}

create_app_user() {
    if [ "$APP_USER" = "humanizer" ] && ! id "$APP_USER" >/dev/null 2>&1; then
        log "Creating system user $APP_USER"
        useradd --system --home-dir "$APP_DIR" --shell /usr/sbin/nologin "$APP_USER"
    fi
    # All git, pip and npm commands run as $APP_USER, so it owns the whole app directory.
    chown -R "$APP_USER:$APP_USER" "$APP_DIR"
}

fetch_frontend() {
    if [ -d "$FRONTEND_DIR/.git" ]; then
        log "Updating frontend repo"
        as_app git -C "$FRONTEND_DIR" pull --ff-only
    else
        log "Cloning frontend repo"
        as_app git clone --quiet "$FRONTEND_REPO" "$FRONTEND_DIR" \
            || die "Could not clone $FRONTEND_REPO. If the repo is private, add a deploy key for the $APP_USER user."
    fi
}

write_state() {
    cat > "$STATE_FILE" <<EOF
# Written by deploy/setup_vps.sh; read by deploy/update.sh.
DOMAIN=$DOMAIN
WITH_WWW=$WITH_WWW
API_PORT=$API_PORT
EOF
    chown "$APP_USER:$APP_USER" "$STATE_FILE"
}

set_env() {
    local file="$1" key="$2" value="$3"
    if grep -qE "^$key=" "$file"; then
        sed -i "s|^$key=.*|$key=$value|" "$file"
    else
        printf '%s=%s\n' "$key" "$value" >> "$file"
    fi
}

random_secret() {
    openssl rand -hex 32 2>/dev/null || python3 -c 'import secrets; print(secrets.token_hex(32))'
}

write_backend_env() {
    local env="$BACKEND_DIR/.env" origins="https://$DOMAIN"
    [ "$WITH_WWW" = "1" ] && origins="$origins,https://www.$DOMAIN"
    if [ ! -f "$env" ]; then
        log "Creating backend .env (secrets generated; API keys left empty for you to fill in)"
        cp "$BACKEND_DIR/.env.example" "$env"
        set_env "$env" ADMIN_STATS_TOKEN "$(random_secret)"
        set_env "$env" ANALYTICS_SALT "$(random_secret)"
        # Analytics stays off until you paste your MongoDB Atlas URI here.
        set_env "$env" MONGODB_URI ""
        set_env "$env" MONGODB_DB_NAME "analytics"
        set_env "$env" SITE_ID "$SITE_ID"
    else
        log "Keeping existing backend .env"
    fi
    set_env "$env" CORS_ORIGINS "$origins"
    set_env "$env" TRUSTED_PROXY_COUNT "1"
    set_env "$env" ENABLE_DOCS "false"
    chown "$APP_USER:$APP_USER" "$env"
    chmod 600 "$env"
}

setup_nginx_and_https() {
    local cert="/etc/letsencrypt/live/$DOMAIN/fullchain.pem"
    local tmp
    tmp="$(mktemp)"
    mkdir -p "$ACME_ROOT"

    if [ ! -f "$cert" ]; then
        # Phase 1: HTTP-only site so Let's Encrypt can reach the challenge files.
        log "Adding temporary HTTP-only nginx site for the certificate challenge"
        render_full_nginx_config "$tmp"
        # Keep only the first server block (port 80); the https blocks need the certificate.
        awk '/^server \{/ { n++ } n <= 1' "$tmp" | sed '/^#WWW_START/d' > "$tmp.http"
        mv "$tmp.http" "$tmp"
        apply_nginx_config "$tmp"

        log "Requesting Let's Encrypt certificate for $(server_names)"
        local domains=(-d "$DOMAIN") account=(--register-unsafely-without-email)
        [ "$WITH_WWW" = "1" ] && domains+=(-d "www.$DOMAIN")
        [ -n "$EMAIL" ] && account=(--email "$EMAIL")
        certbot certonly --webroot -w "$ACME_ROOT" --cert-name "$DOMAIN" "${domains[@]}" \
            --agree-tos --non-interactive --keep-until-expiring "${account[@]}" \
            --deploy-hook "systemctl reload nginx" \
            || die "Certificate request failed. Check that $(server_names) point to this server's IP and port 80 is open."
    else
        log "Certificate for $DOMAIN already exists (renewed automatically by certbot's timer)"
    fi

    log "Installing the full nginx site"
    render_full_nginx_config "$tmp"
    apply_nginx_config "$tmp"
    rm -f "$tmp"
}

final_check() {
    local code
    code="$(curl -s -o /dev/null -w '%{http_code}' --resolve "$DOMAIN:443:127.0.0.1" "https://$DOMAIN/api/health" || true)"
    if [ "$code" = "200" ]; then
        log "Done. https://$DOMAIN is live."
    else
        warn "nginx answered $code for https://$DOMAIN/api/health; check: sudo tail -n 50 /var/log/nginx/error.log"
    fi
    cat <<EOF

Next steps:
  1. Optional API keys:  sudo nano $BACKEND_DIR/.env
       MONGODB_URI=mongodb+srv://...   (Atlas usage stats; this VPS's IP must be in Atlas Network Access)
       MONGODB_DB_NAME=analytics  (same name on every website that shares the database)
       DEEPSEEK_API_KEY=sk-...         (the humanizer; required for rewrites)
       TAVILY_API_KEY=tvly-...        (web search in the plagiarism checker)
     then: sudo systemctl restart $SERVICE_NAME
  2. Submit https://$DOMAIN/sitemap.xml in Google Search Console and Bing Webmaster Tools.
  3. Updates later:  sudo bash $BACKEND_DIR/deploy/update.sh
  Logs:  journalctl -u $SERVICE_NAME -f
EOF
}

main "$@"
