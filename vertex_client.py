"""
Vertex AI / Gemini 2.5 Pro client — new google-genai SDK.

Capabilities used:
  • Google Search grounding  — real-time web search with citations
  • URL context              — Gemini fetches and reads HTTPS documents/PDFs
  • Automatic retry          — exponential back-off via tenacity
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Optional

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

from google import genai
from google.genai import types
from google.oauth2 import service_account

from config import (
    SERVICE_ACCOUNT_FILE,
    PROJECT_ID,
    LOCATION,
    MODEL_ID,
    SLEEP_BETWEEN_REQUESTS,
)

logger = logging.getLogger(__name__)

SYSTEM_SEARCH = (
    "You are a world-class ESG research analyst specialising in Indian listed companies "
    "and BRSR (Business Responsibility and Sustainability Reporting). "
    "Extract precise, numeric ESG data. Always include URL sources for every data point. "
    "When data is unavailable, return null with confidence 0. "
    "Return ONLY valid JSON unless explicitly told otherwise."
)

SYSTEM_PLAIN = (
    "You are an expert ESG data structuring agent. "
    "Parse, clean, and return well-structured JSON. "
    "Return ONLY valid JSON — no markdown, no prose."
)


def _make_client() -> genai.Client:
    creds = service_account.Credentials.from_service_account_file(
        SERVICE_ACCOUNT_FILE,
        scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )
    return genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=LOCATION,
        credentials=creds,
    )


class GeminiClient:
    def __init__(self):
        self._client = _make_client()
        self._search_tool = types.Tool(google_search=types.GoogleSearch())
        logger.info(f"GeminiClient ready — model={MODEL_ID} project={PROJECT_ID}")

    # ------------------------------------------------------------------ #
    # INTERNAL                                                             #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _extract_citations(response) -> list[dict]:
        citations = []
        try:
            for candidate in response.candidates:
                gm = getattr(candidate, "grounding_metadata", None)
                if gm is None:
                    continue
                for chunk in getattr(gm, "grounding_chunks", []):
                    web = getattr(chunk, "web", None)
                    if web:
                        citations.append({
                            "uri":   getattr(web, "uri",   ""),
                            "title": getattr(web, "title", ""),
                        })
        except Exception as e:
            logger.debug(f"Citation extraction warning: {e}")
        return citations

    @staticmethod
    def _parse_json(text: str) -> Any:
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "",       text)
        return json.loads(text)

    def _generate(
        self,
        prompt: str,
        *,
        use_search: bool = True,
        system: str = SYSTEM_SEARCH,
        extra_parts: Optional[list] = None,
    ):
        """Low-level generate_content call."""
        tools = [self._search_tool] if use_search else None
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            tools=tools,
            temperature=0.1,
            max_output_tokens=16384,
        )
        contents: list = []
        if extra_parts:
            contents.extend(extra_parts)
        contents.append(prompt)

        return self._client.models.generate_content(
            model=MODEL_ID,
            contents=contents,
            config=cfg,
        )

    # ------------------------------------------------------------------ #
    # PUBLIC API                                                           #
    # ------------------------------------------------------------------ #
    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=5, max=60),
        retry=retry_if_exception_type(Exception),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def search_and_extract(self, prompt: str) -> dict:
        """
        Web-grounded generation.
        Returns {"text": str, "citations": list, "parsed": Any|None}
        """
        time.sleep(SLEEP_BETWEEN_REQUESTS)
        response = self._generate(prompt, use_search=True)
        text = response.text
        citations = self._extract_citations(response)
        parsed = None
        try:
            parsed = self._parse_json(text)
        except Exception:
            pass
        return {"text": text, "citations": citations, "parsed": parsed}

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=5, max=60),
        retry=retry_if_exception_type(Exception),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def search_and_extract_json(self, prompt: str) -> tuple[Any, list]:
        """
        Guaranteed JSON return.
        Falls back to plain-model JSON fix if grounded response is prose.
        Returns (parsed_object, citations).
        """
        result = self.search_and_extract(prompt)
        citations = result["citations"]

        if result["parsed"] is not None:
            return result["parsed"], citations

        raw_text = (result.get("text") or "").strip()
        if not raw_text:
            logger.warning("Grounded response had empty text; returning empty dict")
            return {}, citations

        logger.debug("JSON parse failed; asking plain model to normalise…")
        time.sleep(SLEEP_BETWEEN_REQUESTS)
        fix = self._client.models.generate_content(
            model=MODEL_ID,
            contents=(
                f"Convert the following text into valid JSON. "
                f"Return ONLY the JSON, no markdown.\n\n{raw_text}"
            ),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PLAIN,
                temperature=0,
                max_output_tokens=8192,
                response_mime_type="application/json",
            ),
        )
        parsed = self._parse_json(fix.text)
        return parsed, citations

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=5, max=60),
        retry=retry_if_exception_type(Exception),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def read_url_and_extract(self, url: str, prompt: str) -> dict:
        """
        Pass a URL as inline context so Gemini fetches and reads the document,
        then answers the prompt against it.
        """
        time.sleep(SLEEP_BETWEEN_REQUESTS)
        url_context = f"Please read this document at the following URL:\n{url}\n\n"
        response = self._generate(
            prompt,
            use_search=True,
            extra_parts=[url_context],
        )
        text = response.text
        parsed = None
        try:
            parsed = self._parse_json(text)
        except Exception:
            pass
        return {"text": text, "parsed": parsed, "url": url}

    def plain_json(self, prompt: str) -> Any:
        """No search grounding — structured JSON output mode."""
        time.sleep(SLEEP_BETWEEN_REQUESTS)
        response = self._client.models.generate_content(
            model=MODEL_ID,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PLAIN,
                temperature=0,
                max_output_tokens=8192,
                response_mime_type="application/json",
            ),
        )
        return self._parse_json(response.text)
