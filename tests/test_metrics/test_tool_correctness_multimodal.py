import pytest

from deepeval.metrics import ToolCorrectnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, MLLMImage, ToolCall


class FixedToolJudge(DeepEvalBaseLLM):
    def __init__(self):
        super().__init__()
        self.prompts = []

    def load_model(self):
        return None

    def get_model_name(self):
        return "fixed tool judge"

    def supports_multimodal(self):
        return True

    def generate(self, prompt, schema=None):
        self.prompts.append(prompt)
        return '{"score": 0.25, "reason": "A better tool was available"}'

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("with_available_tools", [False, True])
def test_multimodal_tool_selection(async_mode, with_available_tools):
    judge = FixedToolJudge()
    image = MLLMImage(url="https://example.com/cat.png")
    search = ToolCall(name="WebSearch")
    image_analysis = ToolCall(name="ImageAnalysis")
    metric = ToolCorrectnessMetric(
        available_tools=[search, image_analysis] if with_available_tools else None,
        model=judge,
        async_mode=async_mode,
        eval_mode="llm",
    )

    metric.measure(
        LLMTestCase(
            input=f"Describe this cat {image}",
            tools_called=[search],
            expected_tools=[search],
        ),
        _show_indicator=False,
    )

    if with_available_tools:
        assert metric.score == 0.25
        assert len(judge.prompts) == 1
        assert str(image) in judge.prompts[0]
        assert "A better tool was available" in metric.reason
    else:
        assert metric.score == 1.0
        assert not judge.prompts
