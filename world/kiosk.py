"""Optional read-only lookup. Only the fixed alphabet on the simulated keyboard can leave the world."""
from __future__ import annotations

import json
import re
import time
from http.client import HTTPSConnection, HTTPException
from urllib.parse import urlencode


class Kiosk:
    def __init__(self):
        self.ready_at = 0.0

    def lookup(self, keys):
        if not re.fullmatch("[А-ЯЁ]{1,18}", keys):
            return "Введите слово"
        now = time.monotonic()
        if now < self.ready_at:
            return "Подождите несколько секунд"
        self.ready_at = now + 10
        params = urlencode(dict(action="query", generator="search", gsrsearch=keys.lower(), gsrlimit=1,
                                prop="extracts", exintro=1, explaintext=1, exchars=175, format="json", formatversion=2))
        # No redirects, cookie store, system browser, credentials or arbitrary destination.
        client = HTTPSConnection("ru.wikipedia.org", timeout=2)
        try:
            client.request("GET", "/w/api.php?" + params, headers={
                "User-Agent": "BaddleWorld/1.0 (local educational simulation)"})
            with client.getresponse() as response:
                if response.status != 200:
                    return "Сеть недоступна"
                result = json.loads(response.read(65536))
            if "query" not in result:
                return "Нет совпадений"
            text = result["query"]["pages"][0]["extract"]
            return " ".join(text.split())[:140]
        except (OSError, HTTPException, ValueError, TypeError, IndexError, KeyError, AttributeError):
            return "Сеть недоступна"
        finally:
            client.close()
