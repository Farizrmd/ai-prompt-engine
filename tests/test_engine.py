"""Tests for AI Prompt Engine."""

import pytest
from src.templates.engine import PromptTemplate, PromptChain


class TestPromptTemplate:
    def test_basic_render(self):
        t = PromptTemplate("Hello {{name}}, welcome to {{place}}!")
        result = t.render(name="Alice", place="Wonderland")
        assert result == "Hello Alice, welcome to Wonderland!"

    def test_variable_extraction(self):
        t = PromptTemplate("Write about {{topic}} in {{style}} style for {{audience}}")
        assert set(t.variables) == {"topic", "style", "audience"}

    def test_missing_variable(self):
        t = PromptTemplate("Hello {{name}}, you are {{age}} years old.")
        with pytest.raises(ValueError, match="Missing variables"):
            t.render(name="Alice")

    def test_system_message_render(self):
        t = PromptTemplate(
            "Summarize {{text}}",
            system_message="You are a {{role}} assistant.",
        )
        assert t.render_system(role="helpful") == "You are a helpful assistant."

    def test_complex_jinja(self):
        template = """{% if items %}
Items: {% for item in items %}- {{ item }}{% endfor %}
{% else %}No items{% endif %}"""
        t = PromptTemplate(template)
        result = t.render(items=["a", "b", "c"])
        assert "- a" in result
        assert "- b" in result

    def test_to_dict(self):
        t = PromptTemplate("Hello {{name}}", system_message="Be nice")
        d = t.to_dict()
        assert d["template"] == "Hello {{name}}"
        assert d["system_message"] == "Be nice"
        assert "name" in d["variables"]


class TestPromptChain:
    def test_chain_steps(self):
        chain = PromptChain()
        t1 = PromptTemplate("Analyze: {{input}}")
        t2 = PromptTemplate("Based on {{previous_output}}, suggest improvements.")
        chain.add_step(t1).add_step(t2)
        assert len(chain.steps) == 2


@pytest.mark.asyncio
async def test_health_endpoint():
    from httpx import AsyncClient, ASGITransport
    from src.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get("/docs")
    assert resp.status_code == 200
