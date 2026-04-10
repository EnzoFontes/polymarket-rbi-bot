"""AI-powered probability estimator with multi-provider support.

Supported providers:
- **ollama** (default, free, local): Runs models like llama3.1, qwen2.5, mistral
- **gemini** (free): Google Gemini Flash with Google Search grounding for real-time news
- **openrouter**: Free-tier models via OpenAI-compatible API
- **anthropic**: Claude API (requires paid API key)
"""

from __future__ import annotations

import json
from datetime import datetime

import httpx
from loguru import logger

from config.settings import AIConfig
from data.models import AnalysisResult, MarketData, ProbabilityEstimate
from strategies.base_strategy import BaseStrategy

SYSTEM_PROMPT = """You are an expert calibrated probability estimator for prediction markets.
Given a market question, estimate the TRUE probability of the YES outcome.

CRITICAL RULES:
- Be well-calibrated: when you say 70%, events should happen ~70% of the time
- Do NOT anchor on the current market price — estimate independently first
- Consider base rates, current evidence, recent news, and potential for surprises
- Consider how much time remains until resolution
- For SPORTS: consider team form, head-to-head records, injuries, home/away, and over/under historical averages
- For POLITICS: consider polling data, incumbent advantage, historical precedent
- For GEOPOLITICS: consider current tensions, diplomatic signals, and escalation patterns
- For CRYPTO/FINANCE: consider current price, trend, volatility, and macro conditions
- Penalize extreme probabilities: rarely go above 0.92 or below 0.08 unless overwhelming evidence
- If you have very little information, set confidence to "low"
- Only set confidence "high" when you have strong evidence AND domain knowledge

Confidence guide:
- "high": strong evidence, clear historical pattern, you'd bet on this yourself
- "medium": reasonable estimate with some uncertainty, most common level
- "low": very uncertain, limited data, pure speculation — AVOID trading on these

You MUST respond with valid JSON matching this exact schema:
{
  "probability": <float between 0.01 and 0.99>,
  "confidence": "<high|medium|low>",
  "reasoning": "<your reasoning in 2-3 sentences>",
  "key_factors": ["<factor 1>", "<factor 2>", "<factor 3>"]
}"""


def _build_user_prompt(market: MarketData) -> str:
    """Build the user prompt from market data."""
    return (
        f"Market Question: {market.question}\n"
        f"Category: {market.category}\n"
        f"Current YES Price: ${market.last_price_yes:.2f}\n"
        f"Current NO Price: ${market.last_price_no:.2f}\n"
        f"24h Volume: ${market.volume_24h:,.0f}\n"
        f"Liquidity: ${market.liquidity:,.0f}\n"
        f"End Date: {market.end_date}\n"
        f"Today: {datetime.now().strftime('%Y-%m-%d')}\n\n"
        f"Estimate the probability of YES. Respond ONLY with the JSON object."
    )


def _parse_estimate(raw: str) -> ProbabilityEstimate:
    """Parse JSON string into a validated ProbabilityEstimate.

    Handles common LLM quirks: markdown fences, thinking tags, leading text.
    """
    import re

    text = raw.strip()

    # Strip <think>...</think> blocks (qwen3 thinking mode)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Strip incomplete <think> blocks (thinking not closed)
    if "<think>" in text and "</think>" not in text:
        text = text.split("<think>")[0].strip()

    # Strip markdown code fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3].strip()

    # Extract JSON object if surrounded by other text
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    if not text:
        raise ValueError("Empty response after stripping think tags")

    data = json.loads(text)

    # Handle nested structure (some models wrap in extra object)
    if "probability" not in data and len(data) == 1:
        inner = next(iter(data.values()))
        if isinstance(inner, dict) and "probability" in inner:
            data = inner

    return ProbabilityEstimate(**data)


class AIAnalyzer(BaseStrategy):
    """Multi-provider AI probability estimator.

    Supports Ollama (free/local), OpenRouter (free tier), and Anthropic (paid).
    All providers return structured JSON parsed into ProbabilityEstimate.
    """

    def __init__(self, config: AIConfig) -> None:
        self.config = config
        self._http = httpx.AsyncClient(timeout=300.0)

    async def estimate_probability(self, market: MarketData) -> ProbabilityEstimate:
        """Get AI probability estimate using the configured provider.

        For Gemini: falls back to Ollama on rate-limit errors.
        """
        user_prompt = _build_user_prompt(market)

        if self.config.provider == "ollama":
            return await self._call_ollama(user_prompt)
        elif self.config.provider == "gemini":
            try:
                return await self._call_gemini(user_prompt)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429:
                    logger.warning("Gemini rate limited, falling back to Ollama")
                    return await self._call_ollama(user_prompt)
                raise
        elif self.config.provider == "openrouter":
            return await self._call_openrouter(user_prompt)
        elif self.config.provider == "anthropic":
            return await self._call_anthropic(user_prompt)
        else:
            raise ValueError(f"Unknown AI provider: {self.config.provider}")

    async def _call_ollama(self, user_prompt: str) -> ProbabilityEstimate:
        """Call Ollama local API with JSON format."""
        base = self.config.base_url or "http://localhost:11434"
        url = f"{base}/api/chat"
        ollama_model = "qwen3:8b"  # default fallback model
        payload = {
            "model": ollama_model if self.config.provider != "ollama" else self.config.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "/no_think\n" + user_prompt},
            ],
            "format": "json",
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            },
        }

        for attempt in range(3):
            try:
                resp = await self._http.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                content = data["message"]["content"] or ""
                thinking = data["message"].get("thinking", "") or ""
                # Combine both fields — JSON could be in either one
                combined = content + "\n" + thinking if thinking else content
                logger.debug(f"Ollama raw response: {combined[:500]}")
                return _parse_estimate(combined)
            except httpx.ConnectError:
                logger.error(
                    f"Cannot connect to Ollama at {self.config.base_url}. "
                    f"Is Ollama running? Start it with: ollama serve"
                )
                raise
            except httpx.HTTPStatusError as exc:
                logger.error(f"Ollama API error: {exc.response.status_code}")
                raise
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                logger.warning(
                    f"Failed to parse Ollama response (attempt {attempt + 1}/3): {exc}"
                )
                if attempt == 2:
                    raise

    async def _call_gemini(self, user_prompt: str) -> ProbabilityEstimate:
        """Call Google Gemini API with Google Search grounding for real-time news."""
        model = self.config.model or "gemini-2.0-flash"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/"
            f"models/{model}:generateContent"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.config.api_key,
        }
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": SYSTEM_PROMPT + "\n\n" + user_prompt}
                    ]
                }
            ],
            "tools": [{"googleSearch": {}}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": {
                    "type": "object",
                    "properties": {
                        "probability": {
                            "type": "number",
                            "description": "Float between 0.01 and 0.99",
                        },
                        "confidence": {
                            "type": "string",
                            "enum": ["high", "medium", "low"],
                        },
                        "reasoning": {
                            "type": "string",
                            "description": "Your reasoning",
                        },
                        "key_factors": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": [
                        "probability",
                        "confidence",
                        "reasoning",
                        "key_factors",
                    ],
                },
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_tokens,
            },
        }

        import asyncio

        for attempt in range(3):
            try:
                resp = await self._http.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                content = data["candidates"][0]["content"]["parts"][0]["text"]
                logger.debug(f"Gemini raw response: {content[:500]}")
                return _parse_estimate(content)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429 and attempt < 2:
                    wait = (attempt + 1) * 10
                    logger.warning(f"Gemini rate limited, waiting {wait}s (attempt {attempt + 1}/3)")
                    await asyncio.sleep(wait)
                    continue
                logger.error(
                    f"Gemini API error {exc.response.status_code}: "
                    f"{exc.response.text[:200]}"
                )
                raise
            except (json.JSONDecodeError, KeyError, ValueError, IndexError) as exc:
                logger.warning(
                    f"Failed to parse Gemini response (attempt {attempt + 1}/3): {exc}"
                )
                if attempt == 2:
                    raise

    async def _call_openrouter(self, user_prompt: str) -> ProbabilityEstimate:
        """Call OpenRouter API (OpenAI-compatible) with JSON mode."""
        url = f"{self.config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }

        try:
            resp = await self._http.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return _parse_estimate(content)
        except httpx.HTTPStatusError as exc:
            logger.error(f"OpenRouter API error: {exc.response.status_code}")
            raise
        except (json.JSONDecodeError, KeyError) as exc:
            logger.error(f"Failed to parse OpenRouter response: {exc}")
            raise

    async def _call_anthropic(self, user_prompt: str) -> ProbabilityEstimate:
        """Call Anthropic Claude API with structured output."""
        try:
            from anthropic import AsyncAnthropic
        except ImportError:
            raise ImportError(
                "anthropic package required for provider='anthropic'. "
                "Install with: pip install anthropic"
            )

        client = AsyncAnthropic(api_key=self.config.api_key)
        parsed = await client.messages.parse(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            system=SYSTEM_PROMPT,
            output_format=ProbabilityEstimate,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return parsed.parsed_output

    async def analyze(self, market: MarketData) -> AnalysisResult:
        """Full AI analysis pipeline: estimate probability, return AnalysisResult.

        EV and Kelly calculations are NOT performed here — those are delegated
        to RiskManager.
        """
        estimate = await self.estimate_probability(market)

        return AnalysisResult(
            condition_id=market.condition_id,
            probability=estimate.probability,
            confidence=estimate.confidence,
            reasoning=estimate.reasoning,
            market_price=market.last_price_yes,
            ev=0.0,
            kelly_fraction=0.0,
            recommended_side="pending",
            recommended_size=0.0,
        )

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._http.aclose()


# Backward-compatible alias
ClaudeAnalyzer = AIAnalyzer
