"""List public Zenodo datasets about GNSS interference: licence, access, file sizes."""

import truststore

truststore.inject_into_ssl()
import requests, sys, time

seen = set()
for q in sys.argv[1:]:
    r = requests.get(
        "https://zenodo.org/api/records", params={"q": q, "size": 25, "type": "dataset"}, timeout=60
    )
    if not r.ok:
        print(q, r.status_code, r.text[:200])
        continue
    print("##", q, r.json()["hits"]["total"])
    for h in r.json()["hits"]["hits"]:
        if h["id"] in seen:
            continue
        seen.add(h["id"])
        m = h["metadata"]
        fs = h.get("files", [])
        print(
            h["id"],
            m.get("publication_date"),
            m.get("access_right"),
            (m.get("license") or {}).get("id"),
            "|",
            m["title"][:110],
            "|",
            len(fs),
            "files %.2f GB" % (sum(f["size"] for f in fs) / 1e9),
        )
        for f in fs[:8]:
            print("     ", f["key"][:80], "%.1f MB" % (f["size"] / 1e6))
    time.sleep(1)
