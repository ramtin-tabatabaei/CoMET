#!/usr/bin/env bash
# Start the virtual screen and browser viewer, then run the given command.
set -e
rm -f /tmp/.X99-lock /tmp/.X11-unix/X99
Xvfb :99 -screen 0 1400x900x24 +extension GLX >/tmp/xvfb.log 2>&1 &
for _ in $(seq 40); do xdpyinfo >/dev/null 2>&1 && break; sleep 0.25; done
xdpyinfo >/dev/null 2>&1 || { echo "The virtual screen did not start:" >&2; cat /tmp/xvfb.log >&2; exit 1; }

# The viewer uses system libraries, not the ones bundled with CoppeliaSim.
viewer() { env -u LD_LIBRARY_PATH -u PYTHONPATH "$@"; }
viewer openbox >/tmp/openbox.log 2>&1 &
viewer x11vnc -display :99 -forever -shared -nopw -localhost -rfbport 5900 >/tmp/x11vnc.log 2>&1 &
viewer /usr/bin/websockify --web /usr/share/novnc 6080 localhost:5900 >/tmp/novnc.log 2>&1 &

echo "Viewer: http://localhost:${COMET_PORT:-6080}/vnc.html?autoconnect=true&resize=scale"
exec "$@"
