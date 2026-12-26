"""GET retry policy; POST requests are never blindly retried."""

import time

import httpx


class HttpClient:
    def __init__(self, base_url, headers=None, timeout=30, interval=0, transport=None):
        self.client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers=headers,
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
        )
        self.interval = interval
        self.last = 0

    def request(self, method, path, **kwargs):
        attempts = 3 if method.upper() == "GET" else 1
        for attempt in range(attempts):
            wait = self.interval - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            try:
                r = self.client.request(method, path.lstrip("/"), **kwargs)
            except httpx.TransportError:
                if attempt + 1 == attempts:
                    raise
                time.sleep(2**attempt)
                continue
            if r.status_code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                try:
                    delay = float(r.headers.get("Retry-After", 2**attempt))
                except ValueError:
                    delay = 2**attempt
                time.sleep(min(max(delay, 0), 60))
                continue
            r.raise_for_status()
            return r.json() if r.content else None
        raise RuntimeError("HTTP retry exhausted")

    def close(self):
        self.client.close()
