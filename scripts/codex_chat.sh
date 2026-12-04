#!/usr/bin/env bash
# A persistent conversation with Codex, preserved turn by turn.
#
# The session lives in Codex (`codex exec resume <id>`), so it keeps its own context and
# we are not re-sending the brief every time. Every exchange is also appended here, in
# the repo, because a Codex session id is local state and this consultation is part of
# the research record.
#
#   scripts/codex_chat.sh start  <file>   begin a session from a prompt file
#   scripts/codex_chat.sh say    <file>   send a follow-up from a file
#   scripts/codex_chat.sh ask    "text"   send a follow-up inline
#   scripts/codex_chat.sh id              print the current session id
#
set -uo pipefail
cd /home/girish/Girish/SAFECALLALIGN
export PATH="$HOME/.local/bin:$PATH"

DIR=docs/codex_consult
IDF=$DIR/session_id
LOG=$DIR/transcript.md
RAW=$DIR/raw
mkdir -p "$RAW"
MODEL_CFG=(-c sandbox_mode=read-only -c model_reasoning_effort=high -c features.code_mode_host=true)

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# Codex echoes the prompt, then prints the reply after a lone "codex" line.
reply_only() { awk '/^codex$/{f=1;next} f' "$1" | grep -v '^warning:' | grep -v 'ERROR codex_core'; }

record() {   # record <role> <file-with-text>
  { echo; echo "## $1 — $(stamp)"; echo; cat "$2"; echo; } >> "$LOG"
}

case "${1:-}" in
  start)
    SRC=$2
    OUT=$RAW/$(date -u +%Y%m%dT%H%M%SZ)_start.txt
    codex exec --skip-git-repo-check "${MODEL_CFG[@]}" - < "$SRC" > "$OUT" 2>&1
    grep -m1 'session id:' "$OUT" | awk '{print $3}' > "$IDF"
    record "GIRISH (opening brief)" "$SRC"
    reply_only "$OUT" > /tmp/_cx_reply.$$ && record "CODEX ($(grep -m1 '^model:' "$OUT" | awk '{print $2}'))" /tmp/_cx_reply.$$
    rm -f /tmp/_cx_reply.$$
    echo "session $(cat "$IDF")  ->  $LOG"
    ;;
  say|ask)
    [ -s "$IDF" ] || { echo "no session yet; run: $0 start <file>" >&2; exit 1; }
    SID=$(cat "$IDF")
    if [ "$1" = ask ]; then SRC=$(mktemp); printf '%s\n' "$2" > "$SRC"; else SRC=$2; fi
    OUT=$RAW/$(date -u +%Y%m%dT%H%M%SZ)_turn.txt
    codex exec resume "$SID" "${MODEL_CFG[@]}" - < "$SRC" > "$OUT" 2>&1
    record "GIRISH" "$SRC"
    reply_only "$OUT" > /tmp/_cx_reply.$$ && record "CODEX" /tmp/_cx_reply.$$
    rm -f /tmp/_cx_reply.$$
    [ "$1" = ask ] && rm -f "$SRC"
    echo "appended to $LOG"
    ;;
  id) cat "$IDF" 2>/dev/null || echo "none" ;;
  *) sed -n '3,12p' "$0" ;;
esac
