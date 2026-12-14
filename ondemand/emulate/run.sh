#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# One emulated Open OnDemand session of ondemand/celeris: the basic template's host, find_port and create_passwd,
# before.sh sourced, script.sh run, a proxy that strips /rnode/HOST/PORT as OOD's does, and a browser's requests by
# curl. Usage: bash ondemand/emulate/run.sh PYTHON [WORKDIR]   (PYTHON: an environment with Celeris' dependencies;
# the code is this checkout's). Run it on a compute node or a test machine, not on a shared login node.
set -u
H=$(cd "$(dirname "$0")" && pwd); C=$(cd "$H/../.." && pwd); A=$C/ondemand/celeris; PY=$1
T=${2:-$(mktemp -d)}; mkdir -p "$T"; cp "$H/proxy.py" "$H/render.py" "$T/"
export HOME=$T/home XDG_DATA_HOME=$T/home/.local/share CELERIS_CONFIG_DIR=$T/home/.config/celeris CELERIS_DEVICE=cpu
mkdir -p $HOME
find_port() { $PY -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1])'; }
create_passwd() { tr -cd 'a-zA-Z0-9' < /dev/urandom 2>/dev/null | head -c${1:-8}; }
host=$(hostname)
cat > $T/celeris-web <<W
#!/bin/bash
PYTHONPATH=$C exec $PY -m celeris.webapp "\$@"
W
chmod +x $T/celeris-web
$PY $T/render.py $A/template/before.sh.erb $T/before.sh
$PY $T/render.py $A/template/script.sh.erb $T/script.sh celeris_web=$T/celeris-web celeris_project= celeris_modules= accept_license=1
source $T/before.sh
bash $T/script.sh > $T/output.log 2>&1 &
pid=$!
pp=$(find_port); $PY $T/proxy.py $pp "$host" "$port" & ppid=$!
B="http://127.0.0.1:$pp/rnode/$host/$port"
for i in $(seq 60); do curl -s -o /dev/null "http://127.0.0.1:$port/login" && break; sleep 2; done
echo "== dashboard up after ~$((i*2)) s; output.log:"; head -5 $T/output.log
J=$T/jar; rm -f $J
echo "== no cookie: a browser's GET of the page (expect 303 to the prefixed login)"; curl -s -H "Accept: text/html" -o /dev/null -w "%{http_code} -> %{redirect_url}\n" "$B/project"
echo "== wrong password"; curl -s -o /dev/null -w "%{http_code}\n" -H "Origin: http://127.0.0.1:$pp" -d "password=nope&next=/project" "$B/login"
echo "== the view's form POST (a browser sends its page's Origin)"; curl -s -c $J -o /dev/null -w "%{http_code} -> %{redirect_url}\n" -H "Origin: http://127.0.0.1:$pp" -d "password=$password&next=/project" "$B/login"
echo "== cookie path:"; grep -v '^#' $J | awk 'NF{print $3, $6}'
echo "== GET project with cookie"; curl -s -b $J -o $T/page.html -w "%{http_code}\n" "$B/project"
echo "   absolute paths in the page not below the prefix:"; grep -oE '(src|href|action)="/[^"]*"' $T/page.html | grep -v "/rnode/$host/$port/" | head -5
echo "   prefixed:"; grep -oE '(src|href)="/rnode/[^"]*"' $T/page.html | head -4
js=$(grep -oE 'src="/rnode/[^"]*\.js[^"]*"' $T/page.html | head -1 | sed 's/^src="//;s/"$//')
echo "== script $js"; curl -s -b $J --compressed -o $T/a.js -w "%{http_code} %{size_download} B\n" "http://127.0.0.1:$pp$js"
echo "== api/project"; curl -s -b $J -o $T/api.json -w "%{http_code}\n" "$B/api/project"; head -c 200 $T/api.json; echo
echo "== POST from the proxy's origin (X-Forwarded-Host; expect not 403)"; curl -s -b $J -o $T/post.json -w "%{http_code}\n" -H "Origin: http://127.0.0.1:$pp" -H "Content-Type: application/json" -d "{\"root\": \"$T/proj\", \"create\": true}" "$B/api/project/open?root=$T/proj"; head -c 200 $T/post.json; echo
echo "== POST from another origin (expect 403)"; curl -s -b $J -o /dev/null -w "%{http_code}\n" -H "Origin: http://elsewhere.example" -H "Content-Type: application/json" -d "{\"root\": \"$T/proj2\", \"create\": true}" "$B/api/project/open?root=$T/proj2"
echo "== project made through the proxy:"; ls $T/proj | head -5; test -e $T/proj2 && echo "proj2 exists (should not)"
echo "== logout (POST from the page)"; curl -s -b $J -o /dev/null -w "%{http_code} -> %{redirect_url}\n" -X POST -H "Origin: http://127.0.0.1:$pp" "$B/logout"
kill $ppid; kill $pid; sleep 2; kill -9 $pid 2>/dev/null; echo "== output.log tail"; tail -5 $T/output.log
