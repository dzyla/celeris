# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Renders the app's ERB templates for one test (the few constructs they use), as Open OnDemand would."""
import re, sys
src, dst, ctx = sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:])
s = open(src).read()
def val(expr):
    m = re.match(r"context\.(\w+)\.to_s(\.strip)?$", expr.strip()); return ctx.get(m.group(1), "").strip()
out, keep = [], [True]
for line in s.splitlines():
    t = line.strip()
    m = re.match(r"<%- (unless|if) (.*?) -%>$", t)
    if m:
        e = m.group(2)
        if "empty?" in e: cond = val(e.replace(".empty?", "")) == ""
        elif "==" in e: l, r = e.split("=="); cond = val(l) == r.strip().strip('"')
        cond = (not cond) if m.group(1) == "unless" else cond
        keep.append(keep[-1] and cond); continue
    if t == "<%- end -%>": keep.pop(); continue
    if keep[-1]: out.append(re.sub(r"<%= (.*?) %>", lambda m: val(m.group(1)), line))
open(dst, "w").write("\n".join(out) + "\n")
