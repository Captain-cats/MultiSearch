import asyncio
import json
import logging
import os
import pickle
import numpy as np
import re
import requests
import ray
import random
import torch
import torch.nn.functional as F
from typing import Any, Optional
from urllib.parse import urlparse
from transformers import AutoModel, AutoTokenizer

from utils import generate_response_with_retry
from insite_search import UnifiedSearchAPI

logger = logging.getLogger(__name__)

# Global cache for resources
_RESOURCES = {
    "api_embeddings": None,
    "search_apis": None,
    "name_to_domain": None,
    "url_cache": None,
    "embedding_service": None,
    "unified_search": None,
    "serper_keys": [],
    "serper_idx": 0,
    "jina_keys": [],
    "jina_idx": 0,
}


@ray.remote(num_cpus=4)
class BGEM3Service:
    def __init__(self, model_path):
        print(f"Initializing BGE-M3 Service in separate process on CPU...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=True
            )
            self.model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                low_cpu_mem_usage=False,
                torch_dtype=torch.float32,
                attn_implementation="eager",
            ).eval()
            print("BGE-M3 Service Ready.")
        except Exception as e:
            print(f"Fatal error in BGE-M3 Actor: {e}")
            raise e

    def get_embeddings(self, texts):
        batch_size = 8
        max_length = 1024
        all_embeddings = []

        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]

                encoded_input = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )

                model_output = self.model(**encoded_input)
                sentence_embeddings = model_output.last_hidden_state[:, 0]
                sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)
                all_embeddings.append(sentence_embeddings.numpy())

        if all_embeddings:
            return np.concatenate(all_embeddings, axis=0)
        else:
            return np.array([])


def load_resources(
    search_api_path: str, embeddings_path: str, cache_urls_path: str, model_path: str
):
    """Load search APIs and embeddings into global cache."""
    global _RESOURCES

    if _RESOURCES["search_apis"] is None:
        with open(search_api_path, "r", encoding="utf-8") as f:
            _RESOURCES["search_apis"] = json.load(f)
        _RESOURCES["name_to_domain"] = {
            api["name"]: api["domain"] for api in _RESOURCES["search_apis"]
        }

    if not _RESOURCES["serper_keys"]:
        val = os.getenv("SERPER_API_KEY", "")
        _RESOURCES["serper_keys"] = [k.strip() for k in val.split(",") if k.strip()]

    if not _RESOURCES["jina_keys"]:
        val = os.getenv("JINA_API_KEY", "")
        _RESOURCES["jina_keys"] = [k.strip() for k in val.split(",") if k.strip()]

    if _RESOURCES["api_embeddings"] is None:
        with open(embeddings_path, "rb") as f:
            _RESOURCES["api_embeddings"] = pickle.load(f)

    if _RESOURCES["url_cache"] is None:
        _RESOURCES["url_cache"] = {}
        with open(cache_urls_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                _RESOURCES["url_cache"][data["url"]] = data["content"]

    if _RESOURCES["embedding_service"] is None:
        logger.info(f"Connecting to BGE-M3 Ray Actor...")
        try:
            _RESOURCES["embedding_service"] = BGEM3Service.remote(model_path)
        except Exception as e:
            logger.error(f"Failed to start BGE-M3 Service: {e}")
            raise e

    if _RESOURCES["unified_search"] is None:
        _RESOURCES["unified_search"] = UnifiedSearchAPI(max_results=1)


def get_bge_embeddings(texts: list[str]) -> np.ndarray:
    """Get embeddings via Ray Actor (Process Isolation)."""
    actor = _RESOURCES["embedding_service"]
    try:
        embedding_ref = actor.get_embeddings.remote(texts)
        embeddings = ray.get(embedding_ref)
        return embeddings
    except Exception as e:
        logger.error(f"Error calling BGE-M3 Actor: {e}")
        return np.array([])


def parse_json_response(response: str) -> Any:
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    if "<think>" in response:
        response = response.split("<think>")[-1].strip()

    response = response.strip()
    if response.startswith("```"):
        lines = response.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        response = "\n".join(lines).strip()
    try:
        return json.loads(response)
    except:
        return None


def calculate_f1_score(predicted: list[str], reference: list[str]) -> float:
    if not reference:
        return 1.0 if not predicted else 0.0
    if not predicted:
        return 0.0
    pred_set = set(predicted)
    ref_set = set(reference)
    true_positives = len(pred_set & ref_set)
    false_positives = len(pred_set - ref_set)
    false_negatives = len(ref_set - pred_set)
    if true_positives == 0:
        return 0.0
    precision = true_positives / (true_positives + false_positives)
    recall = true_positives / (true_positives + false_negatives)
    return 2 * (precision * recall) / (precision + recall)


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[dict[str, Any]] = None,
    **kwargs,
) -> float:
    if extra_info is None:
        extra_info = {}

    base_dir = os.path.dirname(os.path.abspath(__file__))
    search_api_path = os.path.join(base_dir, "../SearchAPI/data/search_api.json")
    embeddings_path = os.path.join(
        base_dir, "../SearchAPI/data/search_api_embeddings.pkl"
    )
    cache_urls_path = os.path.join(base_dir, "../SearchAPI/data/cache_urls.jsonl")
    model_path = os.path.join(base_dir, "models/bge-m3")

    try:
        load_resources(search_api_path, embeddings_path, cache_urls_path, model_path)
    except Exception as e:
        logger.error(f"Failed to load resources: {e}")
        return 0.0

    parsed = parse_json_response(solution_str)

    if parsed is None:
        return 0.0

    # === Type 1: Tool Description ===
    if data_source.endswith("type1"):
        if (
            parsed is None
            or not isinstance(parsed, list)
            or not all(isinstance(d, str) for d in parsed)
        ):
            return 0.0

        query_embeddings = get_bge_embeddings(parsed)
        if len(query_embeddings) == 0:
            return 0.0

        api_embeddings = _RESOURCES["api_embeddings"]
        search_apis = _RESOURCES["search_apis"]

        api_norm = api_embeddings / (
            np.linalg.norm(api_embeddings, axis=1, keepdims=True) + 1e-9
        )

        sim_matrix = np.dot(query_embeddings, api_norm.T)
        api_scores = np.max(sim_matrix, axis=0)

        top_indices = np.argsort(api_scores)[::-1][:5]
        retrieved_tools = [search_apis[i]["name"] for i in top_indices]
        reference_apis = extra_info["reference_apis"]

        return calculate_f1_score(retrieved_tools, reference_apis)

    # === Type 2: Interface Selection ===
    elif data_source.endswith("type2"):
        if (
            parsed is None
            or not isinstance(parsed, list)
            or not all(isinstance(d, dict) for d in parsed)
        ):
            return 0.0

        selected_tools = []
        for item in parsed:
            if "name" not in item or "query" not in item:
                return 0.0
            selected_tools.append(item["name"])
        if not selected_tools:
            return 0.0

        if len(selected_tools) > 5:
            return 0.0

        reference_apis = extra_info["reference_apis"]
        reference_answer = extra_info["reference_answer"]
        task = extra_info["task"]

        tool_accuracy = calculate_f1_score(selected_tools, reference_apis)

        target_text = f"{task}\n{reference_answer}"
        page_relevance = asyncio.run(
            _calculate_page_relevance(
                tool_query_list=parsed,
                target_text=target_text,
                cache_urls_path=cache_urls_path,
            )
        )

        return 0.5 * tool_accuracy + 0.5 * page_relevance

    # === Type 3: Final Answer ===
    elif data_source.endswith("type3"):
        if (
            parsed is None
            or not isinstance(parsed, dict)
            or "final_answer" not in parsed
        ):
            return 0.0

        task = extra_info["task"]
        final_answer = parsed["final_answer"]
        reference_answer = extra_info["reference_answer"]

        score = _llm_judge(
            task=task,
            final_answer=final_answer,
            reference_answer=reference_answer,
        )
        return score

    return 0.0


async def _calculate_page_relevance(
    tool_query_list: list[dict[str, str]], target_text: str, cache_urls_path: str
) -> float:
    name_to_domain = _RESOURCES["name_to_domain"]
    search_tasks = []
    for api in tool_query_list:
        name = api["name"]
        query = api["query"]
        if name in name_to_domain and query:
            domain = name_to_domain[name]
            search_tasks.append(
                _get_search_content_async(name, domain, query, cache_urls_path)
            )
        else:
            pass

    if not search_tasks:
        return 0.0

    results = await asyncio.gather(*search_tasks)
    all_snippets = []
    for res in results:
        all_snippets.extend(res)

    if not all_snippets:
        return 0.0

    texts_to_embed = [target_text] + all_snippets
    embeddings = get_bge_embeddings(texts_to_embed)

    if len(embeddings) == 0:
        return 0.0

    target_emb = embeddings[0]
    snippet_embs = embeddings[1:]

    sims = np.dot(snippet_embs, target_emb)

    query_scores = []
    start_idx = 0
    for res in results:
        length = len(res)
        if length == 0:
            query_scores.append(0.0)
            continue

        q_sims = sims[start_idx : start_idx + length]
        start_idx += length

        weights = np.array([1.0 / (i + 1) for i in range(length)])
        weights = weights / np.sum(weights)
        q_score = np.sum(q_sims * weights)
        query_scores.append(q_score)

    return float(np.mean(query_scores))


async def _fetch_url_content(url: str, cache_urls_path: str) -> str:
    if _RESOURCES["url_cache"].get(url):
        return _RESOURCES["url_cache"][url]

    content = ""
    max_retries = 3

    keys = _RESOURCES["jina_keys"]
    if not keys:
        keys = [
            k.strip() for k in os.getenv("JINA_API_KEY", "").split(",") if k.strip()
        ]
        _RESOURCES["jina_keys"] = keys

    user_agents = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
    ]

    total_attempts = max_retries + len(keys)

    for attempt in range(total_attempts):
        use_api_key = attempt >= 2

        jina_api_key = None
        if use_api_key and keys:
            jina_api_key = keys[0]

        headers = {
            "User-Agent": random.choice(user_agents),
            "Content-Type": "application/json",
        }

        if jina_api_key:
            headers["Authorization"] = f"Bearer {jina_api_key}"

        try:
            response = await asyncio.to_thread(
                requests.post,
                "https://r.jina.ai/",
                headers=headers,
                json={"url": url},
                timeout=10,
            )
            if response.status_code == 200:
                content = response.text
                if "Warning: Target URL returned error" in content:
                    content = ""
                break
            if (
                response.status_code in {401, 402, 403, 500}
                or "InsufficientBalanceError" in response.text
            ) and keys:
                logger.warning(
                    f"Jina API key {jina_api_key} exhausted.",
                    response.status_code,
                )
                if keys and keys[0] == jina_api_key:
                    keys.pop(0)
                continue
        except Exception:
            await asyncio.sleep(3)

    if not content:
        return ""

    domain = urlparse(url).netloc
    data = {
        "domain": domain,
        "url": url,
        "content": content,
        "level": -1,
        "outlinks": [],
    }
    try:
        with open(cache_urls_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
        _RESOURCES["url_cache"][url] = content
    except Exception:
        pass

    return content


async def _get_search_content_async(
    name: str, domain: str, query: str, cache_urls_path: str
) -> list[str]:
    supported_platforms = {
        "Stack Overflow",
        "GitHub",
        "arXiv",
        "Amazon",
        "IMDb",
        "Nature",
    }

    urls = []
    if name in supported_platforms and _RESOURCES["unified_search"]:
        try:
            results = await asyncio.to_thread(
                _RESOURCES["unified_search"].search, name, query
            )
            urls = [item["url"] for item in results]
        except Exception:
            pass
    else:
        keys = _RESOURCES["serper_keys"]
        if not keys:
            keys = [
                k.strip()
                for k in os.getenv("SERPER_API_KEY", "").split(",")
                if k.strip()
            ]
            _RESOURCES["serper_keys"] = keys

        if keys:
            search_query = f"{query} site:{domain}"
            payload = json.dumps({"q": search_query})

            while keys:
                serper_api_key = keys[0]

                headers = {
                    "X-API-KEY": serper_api_key,
                    "Content-Type": "application/json",
                }

                try:
                    resp = await asyncio.to_thread(
                        requests.post,
                        "https://google.serper.dev/search",
                        headers=headers,
                        data=payload,
                        timeout=10,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        for item in data.get("organic", [])[:1]:
                            if "link" in item:
                                urls.append(item["link"])
                        break
                    elif (
                        resp.status_code in {400, 401, 402, 403, 500}
                        or "Not enough credits" in resp.text
                    ):
                        logger.warning(
                            f"Serper API key {serper_api_key} exhausted.",
                            resp.status_code,
                        )
                        if keys:
                            keys.pop(0)
                        continue
                except Exception:
                    break

    if not urls:
        return []

    tasks = [_fetch_url_content(url, cache_urls_path) for url in urls]
    contents = await asyncio.gather(*tasks)
    contents = [c for c in contents if c.strip()]
    return contents


def _llm_judge(task: str, final_answer: str, reference_answer: str) -> float:
    prompt_path = "prompts/evaluation.txt"
    with open(prompt_path, "r", encoding="utf-8") as f:
        prompt_template = f.read()

    prompt = (
        prompt_template.replace("{task}", task)
        .replace("{reference_answer}", reference_answer)
        .replace("{final_answer}", str(final_answer))
    )

    try:
        response = generate_response_with_retry(model="gpt-4o-mini", prompt=prompt)
        response = parse_json_response(response)
        if response is None:
            return 0.0
        completeness = float(response.get("completeness", 0.0))
        accuracy = float(response.get("accuracy", 0.0))
        relevance = float(response.get("relevance", 0.0))
        overall_score = (completeness + accuracy + relevance) / 3.0
        return overall_score / 10.0
    except Exception as e:
        logger.error(f"LLM Judge failed: {e}")
        return 1.0
