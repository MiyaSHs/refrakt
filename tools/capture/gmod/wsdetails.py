# SPDX-License-Identifier: MIT-0
"""Steam Workshop item / collection details via the public (keyless) Steam Web API.

    python3 wsdetails.py coll COLLECTION_ID OUT.json      # children of a collection
    python3 wsdetails.py items ID [ID ...] OUT.json       # plain item ids

Writes the GetPublishedFileDetails records to OUT.json and prints one line per item
(id, result, size, title, tags). Sub-collections (file_type 2) are expanded once.
"""
import json
import sys
import urllib.parse
import urllib.request

API = "https://api.steampowered.com/ISteamRemoteStorage/"


def _post(method, data):
    req = urllib.request.Request(API + method + "/v1/", urllib.parse.urlencode(data).encode(),
                                 headers={"User-Agent": "refrakt-capture"})
    raw = urllib.request.urlopen(req, timeout=60).read()
    return json.loads(raw.decode("utf-8", "replace"))["response"]


def details(ids):
    out = []
    for i in range(0, len(ids), 100):
        chunk = ids[i:i + 100]
        data = {"itemcount": len(chunk)}
        for k, x in enumerate(chunk):
            data[f"publishedfileids[{k}]"] = x
        out += _post("GetPublishedFileDetails", data)["publishedfiledetails"]
    return out


def collection(cid, depth=1):
    r = _post("GetCollectionDetails", {"collectioncount": 1, "publishedfileids[0]": cid})
    ids = []
    for c in r["collectiondetails"][0].get("children", []):
        if c.get("filetype") == 2 and depth > 0:
            ids += collection(c["publishedfileid"], depth - 1)
        elif c.get("filetype") == 0:
            ids.append(c["publishedfileid"])
    return ids


def main():
    mode, args, out = sys.argv[1], sys.argv[2:-1], sys.argv[-1]
    ids = []
    if mode == "coll":
        for c in args:
            ids += collection(c)
    else:
        ids = args
    ids = list(dict.fromkeys(ids))
    d = details(ids)
    json.dump(d, open(out, "w"))
    tot = 0
    for x in d:
        s = int(x.get("file_size", 0) or 0)
        tot += s
        print(x["publishedfileid"], x.get("result"), "%.1fMB" % (s / 1e6), "|", x.get("title", "")[:60], "|",
              ",".join(t["tag"] for t in x.get("tags", [])))
    print("TOTAL", len(d), "%.2f GB" % (tot / 1e9))


if __name__ == "__main__":
    main()
