import json
import os

from openai import BadRequestError, NotFoundError, OpenAI

from src.config import GROQ_API_KEY, GROQ_MODEL

GROQ_MODEL_FALLBACKS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")


class GroqJSONClient:
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        key = api_key or os.getenv("GROQ_API_KEY") or GROQ_API_KEY
        if not key:
            raise RuntimeError("GROQ_API_KEY is required for Groq LLM calls")
        self.client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")
        configured = model or os.getenv("GROQ_MODEL") or GROQ_MODEL
        self.model = configured
        self._candidate_models = list(dict.fromkeys([configured, *GROQ_MODEL_FALLBACKS]))

    def _create(self, model: str, system_prompt: str, user_prompt: str, json_mode: bool):
        kwargs = {
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return self.client.chat.completions.create(**kwargs)

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict:
        last_error = None
        for model in self._candidate_models:
            for json_mode in (True, False):
                try:
                    response = self._create(model, system_prompt, user_prompt, json_mode)
                    self.model = model
                    return json.loads(response.choices[0].message.content or "{}")
                except NotFoundError as exc:
                    last_error = exc
                    break
                except BadRequestError as exc:
                    if "json_validate_failed" not in str(exc) or not json_mode:
                        last_error = exc
                        break
                    last_error = exc
                    continue
                except Exception as exc:
                    last_error = exc
                    break
        raise last_error or RuntimeError("No Groq model could complete the request")

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        last_error = None
        for model in self._candidate_models:
            try:
                response = self._create(model, system_prompt, user_prompt, json_mode=False)
                self.model = model
                return response.choices[0].message.content or ""
            except Exception as exc:
                last_error = exc
        raise last_error or RuntimeError("No Groq model could complete the request")
