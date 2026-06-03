"""Prompt template engine with Jinja2 rendering and variable extraction."""

import re
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
from jinja2 import Environment, BaseLoader, meta, TemplateSyntaxError
from tenacity import retry, stop_after_attempt, wait_exponential

from .config import settings


class PromptTemplate:
    """Represents a versioned prompt template with variable substitution."""

    def __init__(self, template: str, system_message: str = "", variables: list[str] | None = None):
        self.template = template
        self.system_message = system_message
        self.variables = variables or self._extract_variables(template)
        self._env = Environment(loader=BaseLoader())

    @staticmethod
    def _extract_variables(template: str) -> list[str]:
        """Extract variable names from a Jinja2 template."""
        env = Environment(loader=BaseLoader())
        try:
            ast = env.parse(template)
            return list(meta.find_undeclared_variables(ast))
        except TemplateSyntaxError:
            # Fallback: regex extraction
            return list(set(re.findall(r"\{\{\s*(\w+)\s*\}\}", template)))

    def render(self, **kwargs: Any) -> str:
        """Render the template with provided variables."""
        template = self._env.from_string(self.template)
        missing = set(self.variables) - set(kwargs.keys())
        if missing:
            raise ValueError(f"Missing variables: {missing}. Required: {self.variables}")
        return template.render(**kwargs)

    def render_system(self, **kwargs: Any) -> str:
        """Render the system message with provided variables."""
        if not self.system_message:
            return ""
        template = self._env.from_string(self.system_message)
        return template.render(**kwargs)

    def to_dict(self) -> dict:
        return {
            "template": self.template,
            "system_message": self.system_message,
            "variables": self.variables,
        }


class PromptChain:
    """Chain multiple prompts together, passing outputs as inputs."""

    def __init__(self):
        self.steps: list[tuple[PromptTemplate, dict]] = []

    def add_step(self, template: PromptTemplate, static_vars: dict | None = None):
        self.steps.append((template, static_vars or {}))
        return self

    async def execute(self, initial_vars: dict[str, Any]) -> dict[str, Any]:
        """Execute the chain, passing outputs between steps."""
        context = dict(initial_vars)
        results = []

        for template, static_vars in self.steps:
            merged = {**context, **static_vars}
            rendered = template.render(**merged)
            system = template.render_system(**merged)

            output = await execute_prompt(
                prompt=rendered,
                system_message=system,
            )
            results.append({"prompt": rendered, "output": output})
            context["previous_output"] = output
            context["output"] = output

        return {"steps": results, "final_output": results[-1]["output"] if results else ""}


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
async def execute_prompt(
    prompt: str,
    system_message: str = "",
    model: str = "",
    temperature: float = 0.7,
    max_tokens: int = 2048,
) -> str:
    """Execute a prompt against the OpenAI API."""
    model = model or settings.openai_model
    messages = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": prompt})

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


async def execute_prompt_with_stats(
    prompt: str,
    system_message: str = "",
    model: str = "",
    temperature: float = 0.7,
    max_tokens: int = 2048,
) -> dict:
    """Execute a prompt and return output with usage stats."""
    model = model or settings.openai_model
    messages = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": prompt})

    import time
    start = time.monotonic()

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
        response.raise_for_status()
        data = response.json()

    latency_ms = (time.monotonic() - start) * 1000
    usage = data.get("usage", {})

    return {
        "output": data["choices"][0]["message"]["content"],
        "model": data.get("model", model),
        "latency_ms": round(latency_ms, 2),
        "tokens_used": usage.get("total_tokens", 0),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }
