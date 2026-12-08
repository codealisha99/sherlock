"""Tests for structured JSON parsing/repair in BaseAgent and OpenRouterProvider."""

import json
import re
import unittest
from pydantic import BaseModel, Field

from app.agents.repository_mapper import RepositoryMapperAgent
from app.llm.models import GenerationRequest, GenerationResult
from app.llm.providers.openrouter_provider import OpenRouterProvider


class DummyModel(BaseModel):
    name: str
    count: int
    tags: list[str] = Field(default_factory=list)


class _FakeGateway:
    def __init__(self, text: str):
        self._text = text

    def generate(self, request: GenerationRequest) -> GenerationResult:
        return GenerationResult(
            request_id=request.request_id,
            provider="openrouter",
            model="test/model",
            text=self._text,
        )


class TestStructuredParsingAndProvider(unittest.TestCase):
    def test_gateway_structured_clean_json(self):
        agent = RepositoryMapperAgent(gateway=_FakeGateway('{"name": "test", "count": 42, "tags": ["a", "b"]}'))
        model = agent._query_gateway_structured("prompt", DummyModel)
        self.assertEqual(model.name, "test")
        self.assertEqual(model.count, 42)

    def test_gateway_structured_fenced_markdown(self):
        raw = '```json\n{"name": "fenced", "count": 10, "tags": []}\n```'
        agent = RepositoryMapperAgent(gateway=_FakeGateway(raw))
        model = agent._query_gateway_structured("prompt", DummyModel)
        self.assertEqual(model.name, "fenced")
        self.assertEqual(model.count, 10)

    def test_gateway_structured_with_surrounding_text(self):
        raw = 'Here is the JSON:\n\n{"name": "surrounded", "count": 7, "tags": ["ok"]}\n\nDone!'
        agent = RepositoryMapperAgent(gateway=_FakeGateway(raw))
        model = agent._query_gateway_structured("prompt", DummyModel)
        self.assertEqual(model.name, "surrounded")
        self.assertEqual(model.count, 7)

    def test_gateway_structured_trailing_commas(self):
        raw = '{"name": "trailing", "count": 3, "tags": ["item",],}'
        agent = RepositoryMapperAgent(gateway=_FakeGateway(raw))
        model = agent._query_gateway_structured("prompt", DummyModel)
        self.assertEqual(model.name, "trailing")
        self.assertEqual(model.count, 3)

    def test_openrouter_provider_requires_key(self):
        with self.assertRaises(ValueError):
            OpenRouterProvider(api_key="", model="openai/gpt-4o-mini")


if __name__ == "__main__":
    unittest.main()
