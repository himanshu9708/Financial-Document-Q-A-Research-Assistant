import asyncio
import json
from unittest.mock import patch, AsyncMock
import httpx
from groq import RateLimitError
from langchain_groq import ChatGroq
from src.evaluation.groq_retry import EvaluationGroq
from src.evaluation import findesk_reports as reports


def test_retries():
    response = httpx.Response(
        429, request=httpx.Request("POST", "https://example.test")
    )
    error = RateLimitError("Please try again in 9.81s.", response=response, body=None)
    model = EvaluationGroq.model_construct()
    with patch.object(ChatGroq, "_generate", side_effect=[error, "ok"]), patch(
        "time.sleep"
    ) as wait:
        assert model._generate([]) == "ok"
        wait.assert_called_once_with(10.81)
    response.headers["retry-after"] = "14"
    with patch.object(ChatGroq, "_agenerate", side_effect=[error, "ok"]), patch(
        "asyncio.sleep", new_callable=AsyncMock
    ) as wait:
        assert asyncio.run(model._agenerate([])) == "ok"
        wait.assert_awaited_once_with(15)


def test_resume(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text(
        "".join(
            json.dumps(dict(category=k, question=q, ground_truth=str(r))) + "\n"
            for k, q, r, _ in reports.cases[:35]
        )
    )
    result = dict(answer="test", retrieved_chunks=[], evidence_supported=True)
    with patch(
        "src.generation.rag_chain.answer_question", return_value=result
    ) as ask, patch.object(reports, "score"):
        reports.answers(None, None, None, None, None, tmp_path)
        assert ask.call_count == 15
        assert ask.call_args_list[0].args[0] == reports.cases[35][1]
        assert len(reports.checkpoint(tmp_path)) == 50
