"""Rate-limit handling scoped to the evaluation model."""

import asyncio
import re
import time

from groq import RateLimitError
from langchain_groq import ChatGroq


def retry_delay(error, attempt):
    if attempt >= 6:
        raise error
    headers = error.response.headers
    delay = headers.get("retry-after", "")
    if re.fullmatch(r"\d+(?:\.\d+)?", delay):
        seconds = float(delay)
    else:
        match = re.search(r"try again in ([\d.]+)(ms|s|m|h)\b", str(error), re.I)
        seconds = (
            float(match[1])
            * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[match[2].lower()]
            if match
            else min(60, 10 * 2**attempt)
        )
    if seconds > 120:
        raise error
    print(f"Groq rate limit. Retrying in {seconds+1:.1f}s ({attempt+1}/6).", flush=True)
    return seconds + 1


class EvaluationGroq(ChatGroq):
    def _generate(self, *args, **kwargs):
        for attempt in range(7):
            try:
                return super()._generate(*args, **kwargs)
            except RateLimitError as error:
                time.sleep(retry_delay(error, attempt))

    async def _agenerate(self, *args, **kwargs):
        for attempt in range(7):
            try:
                return await super()._agenerate(*args, **kwargs)
            except RateLimitError as error:
                await asyncio.sleep(retry_delay(error, attempt))
