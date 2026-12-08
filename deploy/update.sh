#!/usr/bin/env bash
# Deploy the latest code from GitHub. Run on every update:
#
#   sudo bash ~/humanizer/backend/deploy/update.sh
#
# Pulls both repos, updates dependencies, rebuilds the site (the live site keeps serving until
# the new build succeeds), restarts the API and re-applies the nginx/systemd templates.
# Only this app's files, service and nginx site are touched.
set -Eeuo pipefail

# Everything runs inside main(), so bash has read the whole script before `git pull`
# can replace this file on disk.
main() {
    local script_dir
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # shellcheck source=deploy/common.sh
    . "$script_dir/common.sh"

    require_root
    load_state
    nginx_site_paths

    local before after
    before="$(as_app git -C "$BACKEND_DIR" rev-parse --short HEAD)"
    log "Pulling backend"
    as_app git -C "$BACKEND_DIR" pull --ff-only
    log "Pulling frontend"
    as_app git -C "$FRONTEND_DIR" pull --ff-only
    after="$(as_app git -C "$BACKEND_DIR" rev-parse --short HEAD)"

    if [ "$before" != "$after" ] && [ "${HUMANIZER_REEXEC:-0}" != "1" ]; then
        # The deploy scripts themselves may have changed: continue with the new version.
        log "Backend changed ($before -> $after); continuing with the updated deploy scripts"
        HUMANIZER_REEXEC=1 exec bash "$BACKEND_DIR/deploy/update.sh"
    fi

    select_node
    check_resources
    migrate_backend_env
    install_backend_deps
    install_service
    restart_service_and_check
    build_and_publish_frontend

    log "Re-applying nginx site"
    local tmp
    tmp="$(mktemp)"
    render_full_nginx_config "$tmp"
    apply_nginx_config "$tmp"
    rm -f "$tmp"

    log "Update complete: backend $(as_app git -C "$BACKEND_DIR" rev-parse --short HEAD), frontend $(as_app git -C "$FRONTEND_DIR" rev-parse --short HEAD)"
}

main "$@"
