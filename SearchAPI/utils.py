"""Utility functions for generating responses from language models."""

import asyncio
import aiohttp
import time
from openai import OpenAI, AsyncOpenAI
import requests


CLOSED_SOURCE_MODELS = {
    "gpt-4o-mini",
    "claude-sonnet-4-6",
    "gemini-2.5-pro",
}

QWEN_MODELS = {
    "Qwen/QwQ-32B",
    "Qwen/Qwen3-8B",
}


def _is_closed_source_model(model: str) -> bool:
    """Return True if the model is in the closed-source model set."""
    return model in CLOSED_SOURCE_MODELS


def generate_response(model: str, prompt: str) -> str:
    try:
        if _is_closed_source_model(model):
            client = OpenAI(
                api_key="sk-xxx",
                base_url="",
            )
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            return response.choices[0].message.content.strip()
        elif model in QWEN_MODELS:
            if model == "Qwen/QwQ-32B":
                client = OpenAI(
                    base_url="https://api-inference.modelscope.cn/v1",
                    api_key="ms-xxx",
                )
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    stream=True,
                )
                reasoning_content = ""
                answer_content = ""
                for chunk in response:
                    reasoning_chunk = chunk.choices[0].delta.reasoning_content
                    answer_chunk = chunk.choices[0].delta.content
                    if reasoning_chunk != "":
                        reasoning_content += reasoning_chunk
                    elif answer_chunk != "":
                        answer_content += answer_chunk
                return answer_content.strip()
            elif model == "Qwen/Qwen3-8B":
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "enable_thinking": True,
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "top_k": 20,
                }
                headers = {
                    "Authorization": "Bearer sk-xxx",
                    "Content-Type": "application/json",
                }
                url = "https://api.siliconflow.cn/v1/chat/completions"
                response = requests.post(url, json=payload, headers=headers)
                result = response.json()

                message = result["choices"][0]["message"]
                reasoning_content = message.get("reasoning_content", "")
                content = message.get("content", "")

                if reasoning_content:
                    return f"<think>{reasoning_content}</think>{content}"
                return content.strip()
    except Exception as e:
        print(f"Error generating response: {e}")
        return ""


def generate_response_with_retry(
    model: str, prompt: str, max_retries: int = 5, retry_delay: float = 1.0
) -> str:
    """
    Generate response with automatic retry on failure.

    Args:
        model: Model name (e.g., 'gpt-4o-mini', 'Qwen', 'QwQ-32B')
        prompt: Input prompt
        max_retries: Maximum number of retry attempts
        retry_delay: Delay between retries in seconds (exponential backoff)

    Returns:
        Generated response or empty string if all retries fail
    """
    for attempt in range(max_retries):
        try:
            response = generate_response(model, prompt)
            if response:
                return response
            print(f"Empty response on attempt {attempt + 1}/{max_retries}")
        except Exception as e:
            print(f"Attempt {attempt + 1}/{max_retries} failed: {e}")

        if attempt < max_retries - 1:
            wait_time = retry_delay * (2**attempt)
            print(f"Retrying in {wait_time:.1f} seconds...")
            time.sleep(wait_time)

    print(f"All {max_retries} attempts failed")
    return ""


async def generate_response_async(model: str, prompt: str) -> str:
    try:
        if _is_closed_source_model(model):
            # DeepWisdom API
            client = AsyncOpenAI(
                api_key="sk-xxx",
                base_url="",
            )
            response = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            return response.choices[0].message.content.strip()
        elif model in QWEN_MODELS:
            if model == "Qwen/QwQ-32B":
                client = AsyncOpenAI(
                    base_url="https://api-inference.modelscope.cn/v1",
                    api_key="ms-xxx",
                )
                response = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    stream=True,
                )
                reasoning_content = ""
                answer_content = ""
                async for chunk in response:
                    reasoning_chunk = chunk.choices[0].delta.reasoning_content
                    answer_chunk = chunk.choices[0].delta.content
                    if reasoning_chunk != "":
                        reasoning_content += reasoning_chunk
                    elif answer_chunk != "":
                        answer_content += answer_chunk
                return answer_content.strip()
            elif model == "Qwen/Qwen3-8B":
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "enable_thinking": True,
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "top_k": 20,
                }
                headers = {
                    "Authorization": "Bearer sk-xxx",
                    "Content-Type": "application/json",
                }
                url = "https://api.siliconflow.cn/v1/chat/completions"
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        url, json=payload, headers=headers
                    ) as response:
                        result = await response.json()

                message = result["choices"][0]["message"]
                reasoning_content = message.get("reasoning_content", "")
                content = message.get("content", "")

                if reasoning_content:
                    return f"<think>{reasoning_content}</think>{content}"
                return content.strip()
    except Exception as e:
        print(f"Error generating response: {e}")
        return ""


async def generate_response_async_with_retry(
    model: str, prompt: str, max_retries: int = 5, retry_delay: float = 1.0
) -> str:
    """
    Generate response asynchronously with automatic retry on failure.

    Args:
        model: Model name (e.g., 'gpt-4o-mini', 'Qwen', 'QwQ-32B')
        prompt: Input prompt
        max_retries: Maximum number of retry attempts
        retry_delay: Delay between retries in seconds (exponential backoff)

    Returns:
        Generated response or empty string if all retries fail
    """
    for attempt in range(max_retries):
        try:
            response = await generate_response_async(model, prompt)
            if response:
                return response
            print(f"Empty response on attempt {attempt + 1}/{max_retries}")
        except Exception as e:
            print(f"Attempt {attempt + 1}/{max_retries} failed: {e}")

        if attempt < max_retries - 1:
            wait_time = retry_delay * (2**attempt)
            print(f"Retrying in {wait_time:.1f} seconds...")
            await asyncio.sleep(wait_time)

    print(f"All {max_retries} attempts failed")
    return ""
