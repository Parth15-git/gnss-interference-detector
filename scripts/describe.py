"""Print description and file list of Zenodo records given by id."""

import truststore

truststore.inject_into_ssl()
import requests, sys, re, html

for i in sys.argv[1:]:
    j = requests.get(f"https://zenodo.org/api/records/{i}", timeout=60).json()
    m = j["metadata"]
    print("=====", i, m["title"], m.get("license"), m.get("access_right"))
    print(html.unescape(re.sub("<[^>]+>", " ", m.get("description", "")))[:2500])
    for f in j.get("files", []):
        print("   ", f["key"], f["size"] / 1e6, "MB", f["links"]["self"])
