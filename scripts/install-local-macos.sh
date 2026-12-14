#!/usr/bin/env bash
# Build, sign with a stable local certificate, and install Handy to /Applications.
#
# Ad-hoc signatures change on every build, so macOS (TCC) silently drops the
# Accessibility/Microphone grants after each reinstall ("Waiting..." although
# the toggle is on). Signing with the same certificate every time keeps the
# designated requirement (bundle id + certificate) stable, so grants survive.
#
# Usage: SIGN_IDENTITY=<sha1-or-name> scripts/install-local-macos.sh [--no-build]
set -euo pipefail
cd "$(dirname "$0")/.."

IDENTITY="${SIGN_IDENTITY:-Claudopus Self-Signed}"
APP=src-tauri/target/release/bundle/macos/Handy.app
DEST=/Applications/Handy.app

if [[ "${1:-}" != "--no-build" ]]; then
  # The updater-signing step at the end fails without TAURI_SIGNING_PRIVATE_KEY;
  # the .app is already bundled by then, so that failure is ignored.
  CMAKE_POLICY_VERSION_MINIMUM=3.5 HANDY_FORCE_AI_STUB=1 \
    bun run tauri build --bundles app || true
fi
[[ -d "$APP" ]] || { echo "No app bundle at $APP" >&2; exit 1; }

ENT=$(mktemp -t handy-ent).plist
cat > "$ENT" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>com.apple.security.device.audio-input</key><true/>
<key>com.apple.security.device.microphone</key><true/>
</dict></plist>
PLIST

osascript -e 'quit app "Handy"' 2>/dev/null || true
sleep 2; pkill -x handy 2>/dev/null || true

rm -rf "$DEST"
cp -R "$APP" "$DEST"
codesign --force --deep --options runtime --entitlements "$ENT" -s "$IDENTITY" "$DEST"
codesign --verify --deep "$DEST"
codesign -d -r- "$DEST" 2>&1 | tail -1
rm -f "$ENT"

open "$DEST"
echo "Installed. If permissions were granted under an older ad-hoc build, run once:"
echo "  tccutil reset Accessibility com.pais.handy   # then re-enable Handy in System Settings"
