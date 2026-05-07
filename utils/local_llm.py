"""
local_llm.py — local vLLM adapter for LLM3-TAMP baseline.

Provides LocalLLMBase as a drop-in replacement for LLMBase.

LLM:  dganochenko/llama-3-8b-chat  (matches CLAMP llm setting)

Set env vars to override:
  VLLM_BASE_URL  (default: http://localhost:8000/v1)
  VLLM_MODEL     (default: dganochenko/llama-3-8b-chat)
"""
from __future__ import annotations

import logging
import os

from openai import OpenAI

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8001/v1")
VLLM_MODEL = os.getenv("VLLM_MODEL", "qwen3-vl-8b")
_QWEN3_NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}

logger = logging.getLogger(__name__)


class LocalGPTChat:
    """Drop-in replacement for GPT_Chat that calls local vLLM."""

    def __init__(
        self,
        engine: str = VLLM_MODEL,
        stop=None,
        max_tokens: int = 1000,
        temperature: float = 0.0,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
    ):
        self.engine = engine
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.freq_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.stop = stop
        self.client = OpenAI(base_url=VLLM_BASE_URL, api_key="EMPTY")

    def get_response(
        self,
        prompt,
        messages=None,
        end_when_error=False,
        max_retry=3,
        temperature=0.0,
        force_json=False,
    ):
        if messages is None:
            messages = [{"role": "user", "content": prompt}]

        conn_success, llm_output = False, ""
        for attempt in range(max_retry):
            try:
                logger.info("[INFO] querying local vLLM ...")
                response = self.client.chat.completions.create(
                    model=self.engine,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=self.max_tokens,
                    top_p=self.top_p,
                    frequency_penalty=self.freq_penalty,
                    presence_penalty=self.presence_penalty,
                    extra_body=_QWEN3_NO_THINK,
                )
                llm_output = response.choices[0].message.content
                conn_success = True
                break
            except Exception as e:
                logger.warning(f"[ERROR] vLLM attempt {attempt + 1}/{max_retry}: {e}")
                if end_when_error:
                    break
        return conn_success, llm_output


class LocalLLMBase:
    """Drop-in replacement for LLMBase that routes to local vLLM."""

    def __init__(self, *args, **kwargs):
        self.llm_gpt = LocalGPTChat()

    def prompt_llm(self, prompt: str, temperature: float = 0.0, force_json: bool = False) -> str:
        logger.info("\n" + "#" * 50)
        logger.info(f"Prompt:\n{prompt}")
        messages = [{"role": "user", "content": prompt}]
        conn_success, llm_output = self.llm_gpt.get_response(
            prompt=None,
            messages=messages,
            end_when_error=False,
            temperature=temperature,
            force_json=force_json,
        )
        if not conn_success:
            raise RuntimeError("Failed to connect to local vLLM at " + VLLM_BASE_URL)
        logger.info(f"LLM output:\n{llm_output}")
        return llm_output
