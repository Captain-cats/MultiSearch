import asyncio
import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
import numpy as np
from FlagEmbedding import BGEM3FlagModel

# Initialize BGE-M3 model (lazy loading)
_model = None

# Global cache for URLs
_url_cache = {}

jina_api_key = "jina_xxx"


def get_embedding_model():
    """Lazy load the embedding model."""
    global _model
    if _model is None:
        _model = BGEM3FlagModel("../GRPO/models/bge-m3", use_fp16=True)
    return _model


def load_cache_urls(cache_path: str = None) -> None:
    """Load cached URL contents into global cache."""
    global _url_cache

    if cache_path is None:
        cache_path = "data/cache_urls.jsonl"

    if not _url_cache:  # Only load if cache is empty
        with open(cache_path, "r", encoding="utf-8") as file:
            for line in file:
                entry = json.loads(line)
                _url_cache[entry["url"]] = entry["content"]

    print(f"Loaded {_url_cache.__len__()} cached URLs.")


def load_test_data(test_data_path: str = None) -> Dict[int, Dict]:
    """Load test data with reference_apis indexed by id."""
    if test_data_path is None:
        test_data_path = os.path.join("data/test_data.json")

    with open(test_data_path, "r", encoding="utf-8") as file:
        test_data = json.load(file)

    # Index by id for quick lookup
    return {item["id"]: item for item in test_data}


async def fetch_url_content(
    url: str,
    cache_path: str = "data/cache_urls.jsonl",
    client: Optional[httpx.AsyncClient] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
    max_retries: int = 3,
) -> str:
    """Fetch URL content using Jina Reader API asynchronously."""
    global _url_cache

    if _url_cache.get(url):
        return _url_cache[url]

    content = ""
    user_agents = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
    ]

    async def _do_request(async_client: httpx.AsyncClient) -> httpx.Response:
        if jina_api_key:
            headers = {
                "Authorization": f"Bearer {jina_api_key}",
                "Content-Type": "application/json",
            }
            return await async_client.post(
                "https://r.jina.ai/",
                headers=headers,
                json={"url": url},
            )

        headers = {
            "User-Agent": random.choice(user_agents),
            "Content-Type": "application/json",
        }
        return await async_client.post(
            "https://r.jina.ai/",
            headers=headers,
            json={"url": url},
        )

    attempts = 0
    async_client = client or httpx.AsyncClient()

    try:
        while True:
            try:
                if semaphore:
                    async with semaphore:
                        response = await _do_request(async_client)
                else:
                    response = await _do_request(async_client)

                if response.status_code == 429:
                    attempts += 1
                    if attempts >= max_retries:
                        break
                    await asyncio.sleep(2 * attempts)
                    continue

                content = response.text if response.status_code == 200 else ""
                if "Warning: Target URL returned error" in content:
                    content = ""
                break
            except Exception:
                attempts += 1
                if attempts >= max_retries:
                    break
                await asyncio.sleep(1 * attempts)
    finally:
        if client is None:
            await async_client.aclose()

    domain = urlparse(url).netloc
    data = {
        "domain": domain,
        "url": url,
        "content": content,
        "level": -1,
        "outlinks": [],
    }

    try:
        with open(cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
        _url_cache[url] = content
    except Exception:
        pass

    return content


async def fetch_urls_concurrently(
    urls: List[str],
    cache_path: str = "data/cache_urls.jsonl",
    concurrency: int = 10,
) -> Dict[str, str]:
    """Fetch multiple URLs concurrently and update the cache."""
    if not urls:
        return {}

    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient() as client:
        tasks = [
            fetch_url_content(
                url,
                cache_path=cache_path,
                client=client,
                semaphore=semaphore,
            )
            for url in urls
        ]
        contents = await asyncio.gather(*tasks, return_exceptions=True)

    results: Dict[str, str] = {}
    for url, content in zip(urls, contents):
        if isinstance(content, Exception):
            results[url] = ""
            continue
        results[url] = content

    return results


def compute_embedding_similarity(text1: str, text2: str) -> float:
    """Compute embedding similarity between two texts using BGE-M3."""
    model = get_embedding_model()
    embeddings_1 = model.encode([text1], batch_size=1, max_length=8192)["dense_vecs"]
    embeddings_2 = model.encode([text2], batch_size=1, max_length=8192)["dense_vecs"]
    similarity = float((embeddings_1 @ embeddings_2.T)[0, 0])
    return similarity


def batch_encode_texts(texts: List[str], batch_size: int = 16) -> np.ndarray:
    """Batch encode texts using BGE-M3 model."""
    if not texts:
        return np.array([])
    model = get_embedding_model()
    embeddings = model.encode(texts, batch_size=batch_size, max_length=8192)[
        "dense_vecs"
    ]
    return embeddings


def compute_similarity_from_embeddings(
    target_emb: np.ndarray, content_embs: np.ndarray
) -> List[float]:
    """Compute similarity between target embedding and content embeddings."""
    if target_emb.size == 0 or content_embs.size == 0:
        return []
    # Ensure target_emb is 2D
    if len(target_emb.shape) == 1:
        target_emb = target_emb.reshape(1, -1)
    similarities = (target_emb @ content_embs.T).flatten().tolist()
    return similarities


def compute_precision_recall_f1(
    selected: set, reference: set
) -> Tuple[float, float, float]:
    """Compute precision, recall, and F1 score."""
    if not selected:
        return 0.0, 0.0, 0.0
    if not reference:
        return 0.0, 0.0, 0.0

    true_positive = len(selected & reference)
    precision = true_positive / len(selected) if selected else 0.0
    recall = true_positive / len(reference) if reference else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return precision, recall, f1


def count_tokens(text: str) -> int:
    """Simple token counting (word-based approximation)."""
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return 0
    return len(text.split())


def score_single_search(
    result_path: str = None,
    test_data_path: str = None,
    cache_path: str = None,
) -> Dict[str, Any]:
    global _url_cache

    if result_path is None:
        raise ValueError("result_path must be provided for single search scoring.")
    if test_data_path is None:
        test_data_path = "data/test_data.json"
    if cache_path is None:
        cache_path = "data/cache_urls.jsonl"

    load_cache_urls(cache_path)
    test_data = load_test_data(test_data_path)

    with open(result_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    results = {
        "tool_selection": {
            "precision": 1.0,  # Single search always uses Google Search
            "recall": 1.0,  # Assuming Google Search is always appropriate
            "f1": 1.0,
            "redundancy_rate": 0.0,  # No redundancy as only one tool
        },
        "query_generation": {"quality": 0.0, "validity": 0.0},
        "final_answer_quality": {
            "completeness": 0.0,
            "accuracy": 0.0,
            "relevance": 0.0,
            "overall": 0.0,
        },
        "cost_efficiency": {
            "token_consumption": 0.0,
            "api_calls": 0.0,
            "step_count": 0.0,
        },
    }

    print("single begin scoring...")

    # ==================== First Pass: Collect all texts and URLs ====================
    items_data = []
    all_target_texts = []  # All target texts (task + reference_answer)
    urls_to_fetch = set()

    total_queries = 0
    invalid_queries = 0

    for item in data:
        task = item.get("task", "")
        reference_answer = item.get("reference_answer", "")
        final_answer = item.get("final_answer", "")
        search_history = item.get("search_history", [])
        evaluation = item.get("evaluation", {})

        target_text = task + "\n" + reference_answer
        all_target_texts.append(target_text)

        task_token_count = 0
        task_api_calls = 0
        max_round = 0
        per_item_urls = []

        for history_item in search_history:
            round_num = history_item.get("round", 0)
            max_round = max(max_round, round_num)

            query = history_item.get("query", "")
            urls = history_item.get("urls", [])

            task_token_count += count_tokens(query)

            if query:
                task_api_calls += 1
                total_queries += 1
                if not urls:
                    invalid_queries += 1

            for url in urls:
                per_item_urls.append(url)
                if url not in _url_cache:
                    urls_to_fetch.add(url)

        task_token_count += count_tokens(final_answer)

        items_data.append(
            {
                "evaluation": evaluation,
                "task_token_count": task_token_count,
                "task_api_calls": task_api_calls,
                "max_round": max_round,
                "urls": per_item_urls,
            }
        )

    # ==================== Fetch missing URLs concurrently ====================
    if urls_to_fetch:
        asyncio.run(
            fetch_urls_concurrently(
                list(urls_to_fetch), cache_path=cache_path, concurrency=64
            )
        )

    # ==================== Build content lists after fetching ====================
    all_content_texts = []  # All retrieved contents (flattened)
    content_indices = []  # Track which contents belong to which item

    for item_data in items_data:
        per_item_urls = item_data["urls"]
        valid_contents = []
        for url in per_item_urls:
            content = _url_cache.get(url, "")
            if content and content.strip():
                valid_contents.append(content)

        start_idx = len(all_content_texts)
        all_content_texts.extend(valid_contents)
        end_idx = len(all_content_texts)
        content_indices.append((start_idx, end_idx))

    # ==================== Batch Encode All Texts ====================
    print(
        f"  Batch encoding {len(all_target_texts)} target texts and {len(all_content_texts)} content texts..."
    )

    # Encode all texts in batches
    target_embeddings = batch_encode_texts(all_target_texts, batch_size=16)
    content_embeddings = batch_encode_texts(all_content_texts, batch_size=16)

    # ==================== Second Pass: Compute metrics using cached embeddings ====================
    quality_scores = []
    completeness_scores = []
    accuracy_scores = []
    relevance_scores = []
    token_counts = []
    api_calls_list = []
    step_counts = []

    for i, item_data in enumerate(items_data):
        # Query quality using pre-computed embeddings
        start_idx, end_idx = content_indices[i]
        if end_idx > start_idx:
            target_emb = target_embeddings[i]
            content_embs = content_embeddings[start_idx:end_idx]
            similarities = compute_similarity_from_embeddings(target_emb, content_embs)
            if similarities:
                quality_scores.append(np.mean(similarities))

        # Final Answer Quality
        evaluation = item_data["evaluation"]
        if evaluation:
            completeness_scores.append(evaluation.get("completeness", 0))
            accuracy_scores.append(evaluation.get("accuracy", 0))
            relevance_scores.append(evaluation.get("relevance", 0))

        # Cost & Efficiency
        token_counts.append(item_data["task_token_count"])
        api_calls_list.append(item_data["task_api_calls"])
        step_counts.append(item_data["max_round"])

    # ==================== Aggregate Results ====================
    results["query_generation"]["quality"] = (
        float(np.mean(quality_scores)) if quality_scores else 0.0
    )
    results["query_generation"]["validity"] = (
        1.0 - (invalid_queries / total_queries) if total_queries > 0 else 0.0
    )

    results["final_answer_quality"]["completeness"] = (
        float(np.mean(completeness_scores)) if completeness_scores else 0.0
    )
    results["final_answer_quality"]["accuracy"] = (
        float(np.mean(accuracy_scores)) if accuracy_scores else 0.0
    )
    results["final_answer_quality"]["relevance"] = (
        float(np.mean(relevance_scores)) if relevance_scores else 0.0
    )
    results["final_answer_quality"]["overall"] = float(
        np.mean(
            [
                results["final_answer_quality"]["completeness"],
                results["final_answer_quality"]["accuracy"],
                results["final_answer_quality"]["relevance"],
            ]
        )
    )

    results["cost_efficiency"]["token_consumption"] = (
        float(np.mean(token_counts)) if token_counts else 0.0
    )
    results["cost_efficiency"]["api_calls"] = (
        float(np.mean(api_calls_list)) if api_calls_list else 0.0
    )
    results["cost_efficiency"]["step_count"] = (
        float(np.mean(step_counts)) if step_counts else 0.0
    )

    return results


def score_multi_search(
    result_path: str = None,
    test_data_path: str = None,
    cache_path: str = None,
    redundancy_threshold: float = 0.7,
    is_filter: bool = False,
) -> Dict[str, Any]:
    """
    Score multi search results.

    Multi search uses multiple APIs, so tool selection metrics are computed.
    The scoring includes:
    1. Tool Selection: precision, recall, f1, redundancy_rate
    2. Query Generation: quality (embedding similarity), validity (non-empty urls ratio)
    3. Final Answer Quality: completeness, accuracy, relevance, overall
    4. Cost & Efficiency: token consumption, API calls, step count

    Args:
        result_path: Path to the multi search results JSONL file
        test_data_path: Path to the test data JSON file with reference_apis
        cache_path: Path to the cached URLs JSONL file
        redundancy_threshold: Threshold for embedding similarity to consider redundant
        is_filter: Whether this is multi search filter variant

    Returns:
        Dictionary containing all scoring metrics
    """
    global _url_cache

    # Set default paths
    if result_path is None:
        raise ValueError("result_path must be provided for multi search scoring.")
    if test_data_path is None:
        test_data_path = "data/test_data.json"
    if cache_path is None:
        cache_path = "data/cache_urls.jsonl"

    # Load data
    load_cache_urls(cache_path)
    test_data = load_test_data(test_data_path)

    with open(result_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    # ==================== First Pass: Collect all texts and URLs ====================
    items_data = []
    all_target_texts = []
    all_api_names = set()  # Collect all unique API names for redundancy calculation
    urls_to_fetch = set()

    total_queries = 0
    invalid_queries = 0

    for item in data:
        task_id = item.get("id")
        task = item.get("task", "")
        reference_answer = item.get("reference_answer", "")
        final_answer = item.get("final_answer", "")
        search_history = item.get("search_history", [])
        evaluation = item.get("evaluation", {})

        ref_data = test_data.get(task_id, {})
        reference_apis = set(ref_data.get("reference_apis", []))

        target_text = task + "\n" + reference_answer
        all_target_texts.append(target_text)

        selected_apis = set()
        task_token_count = 0
        task_api_calls = 0
        max_round = 0
        per_item_urls = []

        for history_item in search_history:
            round_num = history_item.get("round", 0)
            max_round = max(max_round, round_num)

            results_list = history_item.get("results", [])

            for result in results_list:
                name = result.get("name", "")
                query = result.get("query", "")
                urls = result.get("urls", [])

                if name:
                    selected_apis.add(name)

                task_token_count += count_tokens(name)
                task_token_count += count_tokens(query)

                if query:
                    task_api_calls += 1
                    total_queries += 1
                    if not urls:
                        invalid_queries += 1

                for url in urls:
                    per_item_urls.append(url)
                    if url not in _url_cache:
                        urls_to_fetch.add(url)

        # Collect all API names for batch encoding
        all_api_names.update(selected_apis)
        all_api_names.update(reference_apis)

        task_token_count += count_tokens(final_answer)

        items_data.append(
            {
                "task_id": task_id,
                "selected_apis": selected_apis,
                "reference_apis": reference_apis,
                "evaluation": evaluation,
                "task_token_count": task_token_count,
                "task_api_calls": task_api_calls,
                "max_round": max_round,
                "urls": per_item_urls,
            }
        )

    # ==================== Fetch missing URLs concurrently ====================
    if urls_to_fetch:
        asyncio.run(
            fetch_urls_concurrently(
                list(urls_to_fetch), cache_path=cache_path, concurrency=64
            )
        )

    # ==================== Build content lists after fetching ====================
    all_content_texts = []
    content_indices = []

    for item_data in items_data:
        valid_contents = []
        for url in item_data["urls"]:
            content = _url_cache.get(url, "")
            if content and content.strip():
                valid_contents.append(content)

        start_idx = len(all_content_texts)
        all_content_texts.extend(valid_contents)
        end_idx = len(all_content_texts)
        content_indices.append((start_idx, end_idx))

    # ==================== Batch Encode All Texts ====================
    print(
        f"  Batch encoding {len(all_target_texts)} target texts and {len(all_content_texts)} content texts..."
    )

    target_embeddings = batch_encode_texts(all_target_texts, batch_size=16)
    content_embeddings = batch_encode_texts(all_content_texts, batch_size=16)

    # Batch encode all API names for redundancy calculation
    all_api_names_list = list(all_api_names)
    print(f"  Batch encoding {len(all_api_names_list)} unique API names...")
    api_embeddings = batch_encode_texts(all_api_names_list, batch_size=16)
    api_name_to_idx = {name: idx for idx, name in enumerate(all_api_names_list)}

    # ==================== Second Pass: Compute metrics using cached embeddings ====================
    precision_scores = []
    recall_scores = []
    f1_scores = []
    redundancy_scores = []
    quality_scores = []
    completeness_scores = []
    accuracy_scores = []
    relevance_scores = []
    token_counts = []
    api_calls_list = []
    step_counts = []

    for i, item_data in enumerate(items_data):
        selected_apis = item_data["selected_apis"]
        reference_apis = item_data["reference_apis"]

        # Tool Selection metrics
        if selected_apis and reference_apis:
            precision, recall, f1 = compute_precision_recall_f1(
                selected_apis, reference_apis
            )
            precision_scores.append(precision)
            recall_scores.append(recall)
            f1_scores.append(f1)

            redundant_apis = selected_apis - reference_apis
            correct_apis = selected_apis & reference_apis

            if redundant_apis and correct_apis:
                redundant_count = 0
                for redundant_api in redundant_apis:
                    redundant_idx = api_name_to_idx[redundant_api]
                    redundant_emb = api_embeddings[redundant_idx].reshape(1, -1)
                    for correct_api in correct_apis:
                        correct_idx = api_name_to_idx[correct_api]
                        correct_emb = api_embeddings[correct_idx].reshape(1, -1)
                        sim = float((redundant_emb @ correct_emb.T)[0, 0])
                        if sim >= redundancy_threshold:
                            redundant_count += 1
                            break
                redundancy_rate = (
                    redundant_count / len(selected_apis) if selected_apis else 0.0
                )
            else:
                redundancy_rate = 0.0
            redundancy_scores.append(redundancy_rate)
        elif selected_apis:
            precision_scores.append(0.0)
            recall_scores.append(0.0)
            f1_scores.append(0.0)
            redundancy_scores.append(0.0)

        # Query quality using pre-computed embeddings
        start_idx, end_idx = content_indices[i]
        if end_idx > start_idx:
            target_emb = target_embeddings[i]
            content_embs = content_embeddings[start_idx:end_idx]
            similarities = compute_similarity_from_embeddings(target_emb, content_embs)
            if similarities:
                quality_scores.append(np.mean(similarities))

        # Final Answer Quality
        evaluation = item_data["evaluation"]
        if evaluation:
            completeness_scores.append(evaluation.get("completeness", 0))
            accuracy_scores.append(evaluation.get("accuracy", 0))
            relevance_scores.append(evaluation.get("relevance", 0))

        # Cost & Efficiency
        token_counts.append(item_data["task_token_count"])
        api_calls_list.append(item_data["task_api_calls"])
        step_counts.append(item_data["max_round"])

    # ==================== Aggregate Results ====================
    results = {
        "tool_selection": {
            "precision": float(np.mean(precision_scores)) if precision_scores else 0.0,
            "recall": float(np.mean(recall_scores)) if recall_scores else 0.0,
            "f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
            "redundancy_rate": (
                float(np.mean(redundancy_scores)) if redundancy_scores else 0.0
            ),
        },
        "query_generation": {
            "quality": float(np.mean(quality_scores)) if quality_scores else 0.0,
            "validity": (
                1.0 - (invalid_queries / total_queries) if total_queries > 0 else 0.0
            ),
        },
        "final_answer_quality": {
            "completeness": (
                float(np.mean(completeness_scores)) if completeness_scores else 0.0
            ),
            "accuracy": float(np.mean(accuracy_scores)) if accuracy_scores else 0.0,
            "relevance": float(np.mean(relevance_scores)) if relevance_scores else 0.0,
            "overall": 0.0,
        },
        "cost_efficiency": {
            "token_consumption": float(np.mean(token_counts)) if token_counts else 0.0,
            "api_calls": float(np.mean(api_calls_list)) if api_calls_list else 0.0,
            "step_count": float(np.mean(step_counts)) if step_counts else 0.0,
        },
    }

    results["final_answer_quality"]["overall"] = float(
        np.mean(
            [
                results["final_answer_quality"]["completeness"],
                results["final_answer_quality"]["accuracy"],
                results["final_answer_quality"]["relevance"],
            ]
        )
    )

    return results


def score_pipeline(
    result_path: str = None,
    test_data_path: str = None,
    cache_path: str = None,
    redundancy_threshold: float = 0.7,
    is_rl: bool = False,
) -> Dict[str, Any]:
    """
    Score pipeline results (both base and RL variants).

    Pipeline results have a different structure with history_log containing:
    - retrieved_tools: list of {name: description} dicts
    - selected_interface: list of {name, query} dicts
    - search_urls: list of URLs
    - summarized_content: string

    The scoring includes:
    1. Tool Selection: precision, recall, f1, redundancy_rate
    2. Query Generation: quality (embedding similarity), validity (non-empty urls ratio)
    3. Final Answer Quality: completeness, accuracy, relevance, overall
    4. Cost & Efficiency: token consumption, API calls, step count

    Args:
        result_path: Path to the pipeline results JSON file
        test_data_path: Path to the test data JSON file with reference_apis
        cache_path: Path to the cached URLs JSONL file
        redundancy_threshold: Threshold for embedding similarity to consider redundant
        is_rl: Whether this is pipeline RL variant (True) or base (False)

    Returns:
        Dictionary containing all scoring metrics
    """
    global _url_cache

    # Set default paths
    if result_path is None:
        raise ValueError("result_path must be provided for pipeline scoring.")
    if test_data_path is None:
        test_data_path = "data/test_data.json"
    if cache_path is None:
        cache_path = "data/cache_urls.jsonl"

    # Load data
    load_cache_urls(cache_path)
    test_data = load_test_data(test_data_path)

    with open(result_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    # ==================== First Pass: Collect all texts and URLs ====================
    items_data = []
    all_target_texts = []
    all_api_names = set()  # Collect all unique API names for redundancy calculation
    urls_to_fetch = set()

    total_queries = 0
    invalid_queries = 0

    for item in data:
        task_id = item.get("id")
        task = item.get("task", "")
        reference_answer = item.get("reference_answer", "")
        final_answer = item.get("final_answer", "")
        history_log = item.get("history_log", [])
        evaluation = item.get("evaluation", {})

        ref_data = test_data.get(task_id, {})
        reference_apis = set(ref_data.get("reference_apis", []))

        target_text = task + "\n" + reference_answer
        all_target_texts.append(target_text)

        selected_apis = set()
        task_token_count = 0
        task_api_calls = 0
        max_round = 0
        per_item_urls = []

        for history_item in history_log:
            round_num = history_item.get("round", 0)
            max_round = max(max_round, round_num)

            selected_interface = history_item.get("selected_interface", [])
            search_urls = history_item.get("search_urls", [])
            summarized_content = history_item.get("summarized_content", "")
            descriptions = history_item.get("descriptions", [])

            for desc in descriptions:
                task_token_count += count_tokens(desc)

            for interface in selected_interface:
                name = interface.get("name", "")
                query = interface.get("query", "")

                if name:
                    selected_apis.add(name)

                task_token_count += count_tokens(name)
                task_token_count += count_tokens(query)

                if query:
                    task_api_calls += 1
                    total_queries += 1

            if selected_interface and not search_urls:
                invalid_queries += len(selected_interface)

            for url in search_urls:
                per_item_urls.append(url)
                if url not in _url_cache:
                    urls_to_fetch.add(url)

            if summarized_content:
                task_token_count += count_tokens(summarized_content)

        # Collect all API names for batch encoding
        all_api_names.update(selected_apis)
        all_api_names.update(reference_apis)

        task_token_count += count_tokens(final_answer)

        items_data.append(
            {
                "task_id": task_id,
                "selected_apis": selected_apis,
                "reference_apis": reference_apis,
                "evaluation": evaluation,
                "task_token_count": task_token_count,
                "task_api_calls": task_api_calls,
                "max_round": max_round,
                "urls": per_item_urls,
            }
        )

    # ==================== Fetch missing URLs concurrently ====================
    if urls_to_fetch:
        asyncio.run(
            fetch_urls_concurrently(
                list(urls_to_fetch), cache_path=cache_path, concurrency=64
            )
        )

    # ==================== Build content lists after fetching ====================
    all_content_texts = []
    content_indices = []

    for item_data in items_data:
        valid_contents = []
        for url in item_data["urls"]:
            content = _url_cache.get(url, "")
            if content and content.strip():
                valid_contents.append(content)

        start_idx = len(all_content_texts)
        all_content_texts.extend(valid_contents)
        end_idx = len(all_content_texts)
        content_indices.append((start_idx, end_idx))

    # ==================== Batch Encode All Texts ====================
    print(
        f"  Batch encoding {len(all_target_texts)} target texts and {len(all_content_texts)} content texts..."
    )

    target_embeddings = batch_encode_texts(all_target_texts, batch_size=16)
    content_embeddings = batch_encode_texts(all_content_texts, batch_size=16)

    # Batch encode all API names for redundancy calculation
    all_api_names_list = list(all_api_names)
    print(f"  Batch encoding {len(all_api_names_list)} unique API names...")
    api_embeddings = batch_encode_texts(all_api_names_list, batch_size=16)
    api_name_to_idx = {name: idx for idx, name in enumerate(all_api_names_list)}

    # ==================== Second Pass: Compute metrics using cached embeddings ====================
    precision_scores = []
    recall_scores = []
    f1_scores = []
    redundancy_scores = []
    quality_scores = []
    completeness_scores = []
    accuracy_scores = []
    relevance_scores = []
    token_counts = []
    api_calls_list = []
    step_counts = []

    for i, item_data in enumerate(items_data):
        selected_apis = item_data["selected_apis"]
        reference_apis = item_data["reference_apis"]

        # Tool Selection metrics
        if selected_apis and reference_apis:
            precision, recall, f1 = compute_precision_recall_f1(
                selected_apis, reference_apis
            )
            precision_scores.append(precision)
            recall_scores.append(recall)
            f1_scores.append(f1)

            redundant_apis = selected_apis - reference_apis
            correct_apis = selected_apis & reference_apis

            if redundant_apis and correct_apis:
                redundant_count = 0
                for redundant_api in redundant_apis:
                    redundant_idx = api_name_to_idx[redundant_api]
                    redundant_emb = api_embeddings[redundant_idx].reshape(1, -1)
                    for correct_api in correct_apis:
                        correct_idx = api_name_to_idx[correct_api]
                        correct_emb = api_embeddings[correct_idx].reshape(1, -1)
                        sim = float((redundant_emb @ correct_emb.T)[0, 0])
                        if sim >= redundancy_threshold:
                            redundant_count += 1
                            break
                redundancy_rate = (
                    redundant_count / len(selected_apis) if selected_apis else 0.0
                )
            else:
                redundancy_rate = 0.0
            redundancy_scores.append(redundancy_rate)
        elif selected_apis:
            precision_scores.append(0.0)
            recall_scores.append(0.0)
            f1_scores.append(0.0)
            redundancy_scores.append(0.0)

        # Query quality using pre-computed embeddings
        start_idx, end_idx = content_indices[i]
        if end_idx > start_idx:
            target_emb = target_embeddings[i]
            content_embs = content_embeddings[start_idx:end_idx]
            similarities = compute_similarity_from_embeddings(target_emb, content_embs)
            if similarities:
                quality_scores.append(np.mean(similarities))

        # Final Answer Quality
        evaluation = item_data["evaluation"]
        if evaluation:
            completeness_scores.append(evaluation.get("completeness", 0))
            accuracy_scores.append(evaluation.get("accuracy", 0))
            relevance_scores.append(evaluation.get("relevance", 0))

        # Cost & Efficiency
        token_counts.append(item_data["task_token_count"])
        api_calls_list.append(item_data["task_api_calls"])
        step_counts.append(item_data["max_round"])

    # ==================== Aggregate Results ====================
    results = {
        "tool_selection": {
            "precision": float(np.mean(precision_scores)) if precision_scores else 0.0,
            "recall": float(np.mean(recall_scores)) if recall_scores else 0.0,
            "f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
            "redundancy_rate": (
                float(np.mean(redundancy_scores)) if redundancy_scores else 0.0
            ),
        },
        "query_generation": {
            "quality": float(np.mean(quality_scores)) if quality_scores else 0.0,
            "validity": (
                1.0 - (invalid_queries / total_queries) if total_queries > 0 else 0.0
            ),
        },
        "final_answer_quality": {
            "completeness": (
                float(np.mean(completeness_scores)) if completeness_scores else 0.0
            ),
            "accuracy": float(np.mean(accuracy_scores)) if accuracy_scores else 0.0,
            "relevance": float(np.mean(relevance_scores)) if relevance_scores else 0.0,
            "overall": 0.0,
        },
        "cost_efficiency": {
            "token_consumption": float(np.mean(token_counts)) if token_counts else 0.0,
            "api_calls": float(np.mean(api_calls_list)) if api_calls_list else 0.0,
            "step_count": float(np.mean(step_counts)) if step_counts else 0.0,
        },
    }

    results["final_answer_quality"]["overall"] = float(
        np.mean(
            [
                results["final_answer_quality"]["completeness"],
                results["final_answer_quality"]["accuracy"],
                results["final_answer_quality"]["relevance"],
            ]
        )
    )

    return results


def print_results(results: Dict[str, Any], title: str = "Scoring Results"):
    """Pretty print scoring results."""
    print(f"\n{'='*60}")
    print(f"{title:^60}")
    print(f"{'='*60}")

    print("\n1. Tool Selection:")
    print(f"   Precision:      {results['tool_selection']['precision']:.4f}")
    print(f"   Recall:         {results['tool_selection']['recall']:.4f}")
    print(f"   F1:             {results['tool_selection']['f1']:.4f}")
    print(f"   Redundancy:     {results['tool_selection']['redundancy_rate']:.4f}")

    print("\n2. Query Generation:")
    print(f"   Validity:       {results['query_generation']['validity']:.4f}")
    print(f"   Quality:        {results['query_generation']['quality']:.4f}")

    print("\n3. Final Answer Quality:")
    print(f"   Completeness:   {results['final_answer_quality']['completeness']:.4f}")
    print(f"   Accuracy:       {results['final_answer_quality']['accuracy']:.4f}")
    print(f"   Relevance:      {results['final_answer_quality']['relevance']:.4f}")
    print(f"   Overall:        {results['final_answer_quality']['overall']:.4f}")

    print("\n4. Cost & Efficiency:")
    print(
        f"   Token Consumption: {results['cost_efficiency']['token_consumption']:.2f}"
    )
    print(f"   API Calls:         {results['cost_efficiency']['api_calls']:.2f}")
    print(f"   Step Count:        {results['cost_efficiency']['step_count']:.2f}")

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    redundancy_threshold = 0.7
    # model_name = "Qwen3-4B"
    model_name = "Qwen3-8B"
    # model_name = "Qwen3-14B"

    # # Test single search scoring
    # print("Scoring Single Search Results...")
    # single_results = score_single_search(
    #     result_path=f"../Baseline/single_search/results/{model_name}-single.jsonl"
    # )
    # print_results(single_results, "Single Search Scoring Results")

    # # Test multi search scoring
    # print("Scoring Multi Search Results...")
    # multi_results = score_multi_search(
    #     result_path=f"../Baseline/multi_search/results/{model_name}-multi.jsonl",
    #     is_filter=False,
    #     redundancy_threshold=redundancy_threshold,
    # )
    # print_results(multi_results, "Multi Search Scoring Results")

    # # Test multi search filter scoring
    # print("Scoring Multi Search Filter Results...")
    # multi_filter_results = score_multi_search(
    #     result_path=f"../Baseline/multi_search/results/{model_name}-multi-filter.jsonl",
    #     is_filter=True,
    #     redundancy_threshold=redundancy_threshold,
    # )
    # print_results(multi_filter_results, "Multi Search Filter Scoring Results")

    # Test pipeline base scoring
    print("Scoring Pipeline Base Results...")
    pipeline_base_results = score_pipeline(
        result_path=f"results/{model_name}-Base.jsonl",
        is_rl=False,
        redundancy_threshold=redundancy_threshold,
    )
    print_results(pipeline_base_results, "Pipeline Base Scoring Results")

    # Test pipeline RL scoring
    print("Scoring Pipeline RL Results...")
    pipeline_rl_results = score_pipeline(
        result_path=f"results/{model_name}-RL.jsonl",
        is_rl=True,
        redundancy_threshold=redundancy_threshold,
    )
    print_results(pipeline_rl_results, "Pipeline RL Scoring Results")

    # # Test search-o1
    # print("Scoring Search-O1 Results...")
    # search_o1_results = score_multi_search(
    #     result_path=f"../Baseline/Search-o1/scripts/results/{model_name}-search-o1.jsonl",
    #     redundancy_threshold=redundancy_threshold,
    # )
    # print_results(search_o1_results, "Search-O1 Scoring Results")

    # # Test search-r1
    # print("Scoring Search-R1 Results...")
    # search_r1_results = score_multi_search(
    #     result_path=f"../Baseline/Search-R1/scripts/results/search-r1.jsonl",
    #     redundancy_threshold=redundancy_threshold,
    # )
    # print_results(search_r1_results, "Search-R1 Scoring Results")

    # # Test webthinker
    # print("Scoring WebThinker Results...")
    # webthinker_results = score_multi_search(
    #     # result_path=f"../Baseline/WebThinker/scripts/results/WebThinker-R1-14B.jsonl",
    #     result_path=f"../Baseline/WebThinker/scripts/results/Qwen3-14B.jsonl",
    #     redundancy_threshold=redundancy_threshold,
    # )
    # print_results(webthinker_results, "WebThinker Scoring Results")

    # Test closed-source models
    print("Scoring Closed-Source Results...")
    closed_source_results = score_pipeline(
        result_path=f"results/claude-sonnet-4-6.json"
    )
    print_results(closed_source_results, "Claude Sonnet 4.6 Scoring Results")
    closed_source_results = score_pipeline(
        result_path=f"results/gemini-2.5-pro.json"
    )
    print_results(closed_source_results, "Gemini 2.5 Pro Scoring Results")
