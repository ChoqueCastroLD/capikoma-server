#!/bin/sh
# Refreshes knowledge/ from the agents' memory (Claude Code). Drops session metadata and the team-session list.
# Usage (Git Bash, from the repo): sh pipeline/sync-knowledge.sh
set -e
MEM="${MEM:-$HOME/.claude/projects/D--mangas/memory}"
OUT="$(dirname "$0")/../knowledge"
SKIP='MEMORY.md sbr-team-sessions.md'
for f in "$MEM"/*.md; do
  n=$(basename "$f")
  case " $SKIP " in *" $n "*) continue;; esac
  awk 'NR==1&&/^---$/{fm=1;print;next} fm&&/^---$/{fm=0;print;next} fm{if($0~/^(name|description):/)print;next} {print}' "$f" \
    | sed -E 's/\[\[([a-z0-9-]+)\]\]/[\1](\1.md)/g' > "$OUT/$n"
done
{ sed -n '1,4p' "$OUT/README.md"; grep -v 'sbr-team-sessions' "$MEM/MEMORY.md"; } > "$OUT/README.md.new"
mv "$OUT/README.md.new" "$OUT/README.md"
grep -rniE 'sk-ant|sk-[a-z0-9]{20}|password *[=:]' "$OUT" && { echo 'possible secret in knowledge/, check before committing'; exit 1; }
echo "knowledge/ refreshed"
