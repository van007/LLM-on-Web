#!/bin/bash
# Fails if any var(--x) used in styles/*.css or JS inline styles is never declared in styles/*.css.
cd "$(dirname "$0")/../.." || exit 1
used=$(grep -ohE 'var\(--[a-zA-Z0-9-]+' styles/*.css app.js ui/*.js tts/*.js onboarding/*.js | sed 's/var(//' | sort -u)
declared=$(grep -ohE '(^|[;{[:space:]])--[a-zA-Z0-9-]+[[:space:]]*:' styles/*.css | grep -oE -- '--[a-zA-Z0-9-]+' | sort -u)
missing=$(comm -23 <(printf '%s\n' "$used") <(printf '%s\n' "$declared") 2>/dev/null || true)
[ -z "$missing" ] && echo "tokens ok" || { echo "undeclared tokens:"; echo "$missing"; exit 1; }
