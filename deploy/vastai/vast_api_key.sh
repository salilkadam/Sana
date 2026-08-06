#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Resolve a Vast.ai API key from a "vault location" and export VAST_API_KEY.
#
# Source this file, then call:  resolve_vast_api_key [<location>]
#
# Supported locations (first match wins if <location> is empty):
#   1. $VAST_API_KEY already set in the environment
#   2. $VAST_API_KEY_FILE  -> a file path (see formats below)
#   3. <location> argument -> a file path, or one of the URI forms below
#   4. ~/.config/vastai/vast_api_key  (where the vastai CLI stores it)
#
# File formats accepted (auto-detected):
#   * plain text : the key on the first non-empty, non-comment line
#   * dotenv     : a line like  VAST_API_KEY=...  /  VASTAI_API_KEY=...
#   * JSON       : an object with one of the keys
#                  vast_api_key / vastai_api_key / api_key / key
#                  (also looks one level deep, e.g. {"vast": {"api_key": ...}})
#
# URI forms:
#   vault://<mount>/<path>#<field>   HashiCorp Vault via the `vault` CLI
#                                    e.g. vault://secret/vastai#api_key
#   op://<vault>/<item>/<field>      1Password via the `op` CLI
#   env://<VAR_NAME>                 another environment variable
#
# The key is never echoed; only a masked prefix is printed.
# -----------------------------------------------------------------------------

_vast_mask() {
    local k="$1"
    if [ "${#k}" -le 8 ]; then
        printf '****'
    else
        printf '%s…%s' "${k:0:4}" "${k: -4}"
    fi
}

_vast_key_from_file() {
    local path="$1"
    [ -r "$path" ] || return 1

    # JSON?
    if head -c 1 "$path" | grep -q '{'; then
        python3 - "$path" <<'PY'
import json, sys
NAMES = ("vast_api_key", "vastai_api_key", "api_key", "key", "VAST_API_KEY", "VASTAI_API_KEY")
try:
    data = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(1)
def find(obj, depth=0):
    if not isinstance(obj, dict) or depth > 2:
        return None
    for n in NAMES:
        v = obj.get(n)
        if isinstance(v, str) and v.strip():
            return v.strip()
    for v in obj.values():
        got = find(v, depth + 1)
        if got:
            return got
    return None
key = find(data)
if not key:
    sys.exit(1)
print(key)
PY
        return $?
    fi

    # dotenv?
    local line
    line=$(grep -m1 -E '^[[:space:]]*(export[[:space:]]+)?(VAST_API_KEY|VASTAI_API_KEY)[[:space:]]*=' "$path" 2>/dev/null || true)
    if [ -n "$line" ]; then
        printf '%s\n' "$line" | sed -E 's/^[[:space:]]*(export[[:space:]]+)?[A-Z_]+[[:space:]]*=[[:space:]]*//; s/^["'\'']//; s/["'\'']$//'
        return 0
    fi

    # plain text: first non-empty, non-comment line
    grep -m1 -E '^[[:space:]]*[^#[:space:]]' "$path" | tr -d '[:space:]"'\'''
}

_vast_key_from_uri() {
    local uri="$1"
    case "$uri" in
        vault://*)
            command -v vault >/dev/null 2>&1 || {
                echo "[vast] 'vault' CLI not found (needed for $uri)" >&2
                return 1
            }
            local rest="${uri#vault://}" field="api_key"
            case "$rest" in *"#"*) field="${rest##*#}"; rest="${rest%%#*}";; esac
            vault kv get -field="$field" "$rest"
            ;;
        op://*)
            command -v op >/dev/null 2>&1 || {
                echo "[vast] '1Password op' CLI not found (needed for $uri)" >&2
                return 1
            }
            op read "$uri"
            ;;
        env://*)
            local var="${uri#env://}"
            printf '%s\n' "${!var}"
            ;;
        *)
            return 2  # not a URI; caller should treat it as a file path
            ;;
    esac
}

resolve_vast_api_key() {
    local location="${1:-}"
    local key=""

    if [ -n "${VAST_API_KEY:-}" ] && [ -z "$location" ]; then
        key="$VAST_API_KEY"
    elif [ -n "$location" ]; then
        key="$(_vast_key_from_uri "$location")" || true
        if [ -z "$key" ]; then
            key="$(_vast_key_from_file "$location")" || true
        fi
        if [ -z "$key" ]; then
            echo "[vast] could not read an API key from: $location" >&2
            return 1
        fi
    elif [ -n "${VAST_API_KEY_FILE:-}" ]; then
        key="$(_vast_key_from_file "$VAST_API_KEY_FILE")" || true
    elif [ -r "$HOME/.config/vastai/vast_api_key" ]; then
        key="$(_vast_key_from_file "$HOME/.config/vastai/vast_api_key")" || true
    fi

    key="$(printf '%s' "$key" | tr -d '[:space:]')"
    if [ -z "$key" ]; then
        cat >&2 <<'EOF'
[vast] No Vast.ai API key found. Provide one of:
         export VAST_API_KEY=...
         export VAST_API_KEY_FILE=/path/to/secret
         pass the vault location as an argument, e.g.
           resolve_vast_api_key /run/secrets/vastai.json
           resolve_vast_api_key vault://secret/vastai#api_key
           resolve_vast_api_key op://Private/vast.ai/api_key
EOF
        return 1
    fi

    export VAST_API_KEY="$key"
    export VASTAI_API_KEY="$key"   # some vastai CLI versions read this name
    echo "[vast] API key loaded ($(_vast_mask "$key"))"
}
