# ztMCP fetch-proxy sidecar (`v0.3.7`)

Small loopback HTTP sidecar that fetches pages with
[`curl_cffi`](https://github.com/lexiforest/curl_cffi) browser impersonation
(`impersonate="chrome"`). It is intended for sites that reject plain `reqwest`
requests (for example Reddit HTML / anti-bot flows) while keeping ztMCP's DOM
sanitizer, BGE-M3 ranking and `<untrusted_web_content>` boundary unchanged.

## Run

```bash
docker build -t ztmcp-fetch-proxy contrib/fetch-proxy
docker run -d --name ztmcp-fetch-proxy --memory 256m \
  -p 127.0.0.1:8890:8890 ztmcp-fetch-proxy

ZTMCP_FETCH_PROXY_URL=http://127.0.0.1:8890 ./target/release/ztmcp --mcp-server
```

## API

`POST /fetch` with `{"url": "https://example.com/page"}` returns:

```json
{"status": 200, "html": "<html>...</html>", "url": "https://example.com/page", "truncated": false}
```

`GET /health` returns `{"ok": true, "domains": N}`.

## Behavior and limits

- `curl_cffi` `Session(impersonate="chrome")` per target domain.
- Cookies and sessions live only in RAM; per-domain TTL is **60 minutes**
  (`ZTMCP_FETCH_PROXY_COOKIE_TTL=3600`, sliding on each request). No disk
  cookie jar is written.
- At most 64 domains are retained in RAM (`ZTMCP_FETCH_PROXY_MAX_DOMAINS`);
  least-recently-used entries are evicted first.
- Response bodies are capped at 12 MiB (`ZTMCP_FETCH_PROXY_MAX_BYTES`).
- ztMCP validates the target URL against its anti-SSRF policy first, then calls
  `POST <ZTMCP_FETCH_PROXY_URL>/fetch`. The proxy's own `(host, port)` is the
  only local endpoint allowlisted for this transport, so neighboring loopback
  and private ports remain blocked.
- ztMCP's Reddit `.json` and JS proof-of-work fallbacks are replayed through the
  same sidecar session; the per-domain cookie jar keeps the solved challenge so
  subsequent fetches of that domain return normal HTML.
