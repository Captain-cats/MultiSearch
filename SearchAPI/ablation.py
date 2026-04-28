import asyncio
import json
import logging
import os
import pickle
import random
import re
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

import torch
import numpy as np
import requests
from tqdm.asyncio import tqdm as async_tqdm
from FlagEmbedding import BGEM3FlagModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import api_config, eval_config
from utils import generate_response_async_with_retry

# Ablation experiment: prompt path for direct API selection without description generation
PROMPT_SELECT_INTERFACE_ABLATION = "prompts/select_interface_ablation.txt"

logger = None

# Global variables for caching
_api_embeddings_cache = None
_url_cache = None
_embedding_model = None
_local_model = None
_local_tokenizer = None
_local_model_path = None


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


def load_local_model(model_path: str):
    """Load local model for inference."""
    global _local_model, _local_tokenizer, _local_model_path
    if _local_model is None:
        logger.info(f"Loading local model from {model_path}...")
        _local_tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        _local_model = AutoModelForCausalLM.from_pretrained(
            model_path, device_map="auto", torch_dtype="auto", trust_remote_code=True
        )
        _local_model_path = model_path
        logger.info("Local model loaded successfully.")


def _generate_local(prompt: str) -> str:
    """Generate response using local model."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]
    text = _local_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    model_inputs = _local_tokenizer([text], return_tensors="pt").to(_local_model.device)

    with torch.no_grad():
        generated_ids = _local_model.generate(
            **model_inputs,
            max_new_tokens=4096,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            do_sample=True,
        )
    generated_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = _local_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response


def setup_logger(log_dir: str = "logs"):
    """Setup logger with file and console handlers."""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = os.path.join(log_dir, f"{timestamp}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    # Suppress verbose logging from third-party libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    global logger
    logger = logging.getLogger()
    logger.info(f"Logger initialized. Log file: {log_file}")


def load_api_embeddings(cache_file: str, search_apis: list[dict[str, str]]):
    """Load API embeddings once at startup."""
    global _api_embeddings_cache

    if _api_embeddings_cache is not None:
        return

    if os.path.exists(cache_file):
        with open(cache_file, "rb") as file:
            _api_embeddings_cache = pickle.load(file)
        logger.info(f"Loaded cached API embeddings from {cache_file}")
    else:
        logger.info("Generating API embeddings...")
        api_descriptions = [
            api.get("name", "") + "\n" + api.get("description", "")
            for api in search_apis
        ]
        _api_embeddings_cache = get_bge_embeddings(api_descriptions)
        if _api_embeddings_cache.size == 0:
            raise RuntimeError("Failed to generate API embeddings")
        with open(cache_file, "wb") as file:
            pickle.dump(_api_embeddings_cache, file)
        logger.info(f"Saved API embeddings to cache file {cache_file}")


def load_url_cache(cache_urls_path: str):
    """Load URL cache from JSONL file."""
    global _url_cache
    _url_cache = {}

    with open(cache_urls_path, "r", encoding="utf-8") as file:
        for line in file:
            try:
                data = json.loads(line)
                _url_cache[data["url"]] = data["content"]
            except Exception:
                continue
    logger.info(f"Loaded {len(_url_cache)} cached URLs from {cache_urls_path}")


def split_data(data_path: str, train_ratio: float):
    """Split data into train and test sets."""
    with open(data_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    random.shuffle(data)
    split_index = int(len(data) * train_ratio)
    train_data = data[:split_index]
    test_data = data[split_index:]

    return train_data, test_data


def prepare_data(
    single_task_path: str,
    multi_task_path: str,
    train_data_path: str,
    test_data_path: str,
    train_ratio: float,
    random_seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Prepare train and test data from single and multi-task files."""
    logger.info(f"train_ratio: {train_ratio}, random_seed: {random_seed}")

    if os.path.exists(train_data_path) and os.path.exists(test_data_path):
        with open(train_data_path, "r", encoding="utf-8") as file:
            train_data = json.load(file)
        with open(test_data_path, "r", encoding="utf-8") as file:
            test_data = json.load(file)
        logger.info(
            f"Loaded existing data: {len(train_data)} train, {len(test_data)} test samples"
        )
        return train_data, test_data

    random.seed(random_seed)

    train_data_single, test_data_single = split_data(single_task_path, train_ratio)
    train_data_multi, test_data_multi = split_data(multi_task_path, train_ratio)

    train_data = train_data_single + train_data_multi
    test_data = test_data_single + test_data_multi

    random.shuffle(train_data)
    random.shuffle(test_data)

    current_id = 1
    for item in train_data:
        item["id"] = current_id
        current_id += 1
    for item in test_data:
        item["id"] = current_id
        current_id += 1

    with open(train_data_path, "w", encoding="utf-8") as file:
        json.dump(train_data, file, indent=4, ensure_ascii=False)
    with open(test_data_path, "w", encoding="utf-8") as file:
        json.dump(test_data, file, indent=4, ensure_ascii=False)
    logger.info(
        f"Created new data: {len(train_data)} train, {len(test_data)} test samples"
    )

    return train_data, test_data


def get_prompt_template(prompt_template_path: str) -> str:
    """Load prompt template from file."""
    with open(prompt_template_path, "r", encoding="utf-8") as file:
        return file.read()


async def generate_description(
    prompt_template_path: str,
    round_num: int,
    max_rounds: int,
    task: str,
    history: str,
    evaluation_model: str,
) -> tuple[bool, list | dict]:
    """Generate tool descriptions or final answer for current round using local model."""
    prompt_template = get_prompt_template(prompt_template_path)
    prompt = (
        prompt_template.replace("{round_num}", str(round_num))
        .replace("{max_rounds}", str(max_rounds))
        .replace("{task}", task)
        .replace("{history}", history if history else "None")
    )
    if round_num == max_rounds:
        prompt += (
            "\nThis is the final round. You MUST provide a final answer if possible."
        )

    loop = asyncio.get_running_loop()
    response = await loop.run_in_executor(None, _generate_local, prompt)

    response = parse_json_response(response)
    logger.info(
        f"Generated Descriptions: prompt {len(prompt)} / response {len(str(response))}"
    )
    if isinstance(response, list):
        return False, response
    elif isinstance(response, dict):
        return True, response
    else:
        return True, {"final_answer": str(response)}


# def get_jina_embeddings(texts: list[str], task: str) -> np.ndarray:
#     """Get embeddings from Jina AI API."""
#     headers = {
#         "Content-Type": "application/json",
#         "Authorization": f"Bearer {api_config.jina_api_key}",
#     }
#     input_data = [{"text": text} for text in texts]
#     data = {
#         "model": api_config.jina_embeddings_model,
#         "task": task,
#         "input": input_data,
#     }
#     try:
#         response = requests.post(
#             api_config.jina_embeddings_url, headers=headers, json=data
#         )
#         response = response.json()
#         embeddings = [item["embedding"] for item in response["data"]]
#         return np.array(embeddings)
#     except Exception as e:
#         logger.error(f"Failed to get Jina embeddings: {e}")
#         return np.array([])


def get_bge_embeddings(texts: list[str]) -> np.ndarray:
    """Get embeddings from local BGE-M3 model."""
    global _embedding_model
    if _embedding_model is None:
        model_path = "../../bge-m3"
        _embedding_model = BGEM3FlagModel(model_path, use_fp16=True)

    output = _embedding_model.encode(texts, batch_size=12, max_length=8192)
    return output["dense_vecs"]


def cosine_similarity(
    query_embedding: np.ndarray, doc_embeddings: np.ndarray
) -> np.ndarray:
    """Calculate cosine similarity between query and document embeddings."""
    query_norm = query_embedding / np.linalg.norm(query_embedding)
    doc_norms = doc_embeddings / np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
    similarities = np.dot(doc_norms, query_norm)
    return similarities


def retrieve_tool(
    descriptions: list[str],
    search_apis: list[dict[str, str]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Retrieve relevant tools based on descriptions using semantic similarity."""
    global _api_embeddings_cache
    query_embeddings = get_bge_embeddings(descriptions)
    if query_embeddings.size == 0:
        logger.error("Failed to generate query embeddings")
        return []

    api_scores = {}
    for query_embedding in query_embeddings:
        similarities = cosine_similarity(query_embedding, _api_embeddings_cache)
        for api_idx, score in enumerate(similarities):
            api = search_apis[api_idx]
            api_key = api["name"]
            if api_key not in api_scores or score > api_scores[api_key]["score"]:
                api_scores[api_key] = {"api": api, "score": score}

    sorted_tools = sorted(api_scores.values(), key=lambda x: x["score"], reverse=True)
    retrieved_tools = [item["api"] for item in sorted_tools[:top_k]]

    return retrieved_tools


async def select_interface(
    prompt_template_path: str,
    round_num: int,
    max_rounds: int,
    task: str,
    history: str,
    retrieved_tools: list[dict[str, str]],
    evaluation_model: str,
) -> list[dict[str, str]]:
    """Select appropriate tools and generate queries for them using local model."""
    prompt_template = get_prompt_template(prompt_template_path)
    prompt = (
        prompt_template.replace("{round_num}", str(round_num))
        .replace("{max_rounds}", str(max_rounds))
        .replace("{task}", task)
        .replace("{history}", history)
        .replace(
            "{tools}",
            str(
                [
                    {"name": tool["name"], "description": tool["description"]}
                    for tool in retrieved_tools
                ]
            ),
        )
    )

    loop = asyncio.get_running_loop()
    response = await loop.run_in_executor(None, _generate_local, prompt)

    response = parse_json_response(response)
    logger.info(
        f"Selected Interface: prompt {len(prompt)} / response {len(str(response))}"
    )
    if isinstance(response, list):
        return response
    return []


async def select_interface_ablation(
    prompt_template_path: str,
    round_num: int,
    max_rounds: int,
    task: str,
    history: str,
    all_tools: list[dict[str, str]],
    evaluation_model: str,
) -> tuple[bool, list | dict]:
    """
    Ablation version: Select APIs directly from all available tools without description-based retrieval.
    Also handles the decision of whether to provide final answer.
    Uses local model for inference.

    Returns:
        tuple: (is_final_answer, response)
            - If is_final_answer is True, response is a dict with 'final_answer'
            - If is_final_answer is False, response is a list of selected APIs with queries
    """
    prompt_template = get_prompt_template(prompt_template_path)
    prompt = (
        prompt_template.replace("{round_num}", str(round_num))
        .replace("{max_rounds}", str(max_rounds))
        .replace("{task}", task)
        .replace("{history}", history if history else "None")
        .replace(
            "{tools}",
            str(
                [
                    {"name": tool["name"], "description": tool["description"]}
                    for tool in all_tools
                ]
            ),
        )
    )
    if round_num == max_rounds:
        prompt += (
            "\nThis is the final round. You MUST provide a final answer if possible."
        )

    loop = asyncio.get_running_loop()
    response = await loop.run_in_executor(None, _generate_local, prompt)

    response = parse_json_response(response)
    logger.info(
        f"Select Interface (Ablation): prompt {len(prompt)} / response {len(str(response))}"
    )

    if isinstance(response, list):
        return False, response
    elif isinstance(response, dict):
        return True, response
    else:
        return True, {"final_answer": str(response)}


async def get_search_result_async(
    query: str, top_k: int, max_retries: int = 5
) -> tuple[list[str], list[str]]:
    """Search the web and fetch content from top-k results asynchronously with retry logic."""
    serper_payload = json.dumps({"q": query})
    serper_headers = {
        "X-API-KEY": api_config.serper_api_key,
        "Content-Type": "application/json",
    }

    for attempt in range(max_retries):
        try:
            resp = await asyncio.to_thread(
                requests.post,
                api_config.serper_url,
                headers=serper_headers,
                data=serper_payload,
            )
            resp.raise_for_status()
            search_results = resp.json()
            break
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2**attempt
                logger.warning(
                    f"Search attempt {attempt + 1}/{max_retries} failed for query '{query}': {e}. "
                    f"Retrying in {wait_time}s..."
                )
                await asyncio.sleep(wait_time)
            else:
                logger.error(
                    f"Failed to retrieve search results after {max_retries} attempts for query '{query}': {e}"
                )
                return [], []

    organic_results = search_results.get("organic", [])
    urls = [result["link"] for result in organic_results[:top_k]]

    tasks = [fetch_url_content(url) for url in urls]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    contents = []
    for result in results:
        if isinstance(result, str):
            contents.append(result)
        elif isinstance(result, Exception):
            logger.warning(f"Failed to fetch content: {result}")

    return urls, contents


async def fetch_url_content(url: str) -> str:
    """Fetch URL content using Jina Reader API with caching.

    Uses paid API if jina_api_key is configured, otherwise uses free mode.
    """
    global _url_cache

    # Check cache first
    if _url_cache.get(url):
        return _url_cache[url]

    content = ""
    cache_urls_path = eval_config.cache_urls_path
    jina_api_key = api_config.jina_api_key

    user_agents = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
    ]

    while True:
        try:
            if jina_api_key:
                # Use paid Jina API
                logger.info("Use paid Jina API")
                headers = {
                    "Authorization": f"Bearer {jina_api_key}",
                    "Content-Type": "application/json",
                }
                response = await asyncio.to_thread(
                    requests.get,
                    f"https://r.jina.ai/{url}",
                    headers=headers,
                    timeout=30,
                )
            else:
                # Use free Jina API
                logger.info("Use free Jina API")
                headers = {
                    "User-Agent": random.choice(user_agents),
                    "Content-Type": "application/json",
                }
                response = await asyncio.to_thread(
                    requests.post,
                    "https://r.jina.ai/",
                    headers=headers,
                    json={"url": url},
                    timeout=30,
                )

            if response.status_code == 429:
                logger.warning(f"Rate limited for {url}, waiting 10s...")
                await asyncio.sleep(10)
                continue

            content = response.text if response.status_code == 200 else ""
            if "Warning: Target URL returned error" in content:
                content = ""
            break

        except Exception as e:
            logger.warning(f"Failed to fetch content from {url}: {e}")
            break

    # Save to cache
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
        _url_cache[url] = content
    except Exception as e:
        logger.warning(f"Failed to save cache for {url}: {e}")

    return content


async def perform_search(
    retrieved_tools: list[dict[str, str]],
    selected_interface: list[dict[str, str]],
    top_k: int,
) -> tuple[list[str], list[str]]:
    """Perform searches across multiple interfaces concurrently.

    Returns:
        tuple: (urls, contents) - lists of URLs and their corresponding contents
    """
    name_to_domain = {api["name"]: api["domain"] for api in retrieved_tools}
    search_tasks = []

    for api in selected_interface:
        name = api.get("name", "")
        if not name:
            continue
        if name not in name_to_domain:
            continue
        query = api.get("query", "")
        if not query:
            continue

        domain = name_to_domain[name]
        search_query = f"{query} site:{domain}"
        search_tasks.append(get_search_result_async(search_query, top_k))

    if not search_tasks:
        return [], []

    results_list = await asyncio.gather(*search_tasks)

    all_urls = []
    all_contents = []
    for urls, contents in results_list:
        all_urls.extend(urls)
        all_contents.extend([content[:12800] for content in contents])

    return all_urls, all_contents


async def summarize_single_content(
    prompt_template: str,
    task: str,
    content: str,
    threshold: int,
    summarize_model: str,
) -> str:
    """Summarize a single content item using API model."""
    prompt = (
        prompt_template.replace("{task}", task)
        .replace("{content}", content)
        .replace("{threshold}", str(threshold))
    )
    response = await generate_response_async_with_retry(summarize_model, prompt)
    response = parse_json_response(response)
    logger.info(
        f"Single Content Summary: prompt {len(prompt)} / response {len(str(response))}"
    )
    if isinstance(response, dict):
        summary = response.get("summary", "")
        return str(summary) if summary else ""
    if isinstance(response, str):
        return response
    return str(response) if response else ""


async def summarize_content(
    prompt_template_path: str,
    task: str,
    search_results: list[str],
    threshold: int,
    summarize_model: str,
) -> dict:
    """Summarize search results concurrently and combine them using API model."""
    if not search_results:
        logger.warning("No search results to summarize")
        return {"summary": ""}

    prompt_template = get_prompt_template(prompt_template_path)

    # Summarize all individual contents concurrently
    summarize_tasks = [
        summarize_single_content(
            prompt_template, task, content, threshold, summarize_model
        )
        for content in search_results
        if content  # Skip empty contents
    ]

    if not summarize_tasks:
        logger.warning("No valid content to summarize")
        return {"summary": ""}

    individual_summaries = await asyncio.gather(*summarize_tasks)

    # Combine and summarize all summaries
    combined_summaries = "\n".join(s for s in individual_summaries if s)

    if not combined_summaries:
        logger.warning("All individual summaries are empty")
        return {"summary": ""}

    prompt = (
        prompt_template.replace("{task}", task)
        .replace("{content}", combined_summaries)
        .replace("{threshold}", str(threshold))
    )

    response = await generate_response_async_with_retry(summarize_model, prompt)
    response = parse_json_response(response)
    logger.info(
        f"Combined Summary: prompt {len(prompt)} / response {len(str(response))}"
    )
    if isinstance(response, dict):
        return response
    return {"summary": str(response)}


async def evaluate_performance(
    prompt_template_path: str,
    task: str,
    reference_answer: str,
    final_answer: str,
    judge_model: str,
) -> dict[str, Any]:
    """Evaluate the quality of the final answer using judge model."""
    prompt_template = get_prompt_template(prompt_template_path)

    prompt = (
        prompt_template.replace("{task}", task)
        .replace("{final_answer}", final_answer)
        .replace("{reference_answer}", reference_answer)
    )
    response = await generate_response_async_with_retry(judge_model, prompt)
    evaluation = parse_json_response(response)
    logger.info(f"Evaluation: prompt {len(prompt)} / response {len(str(evaluation))}")
    if not isinstance(evaluation, dict):
        return {
            "completeness": 0,
            "accuracy": 0,
            "relevance": 0,
        }

    # If no final answer provided, set completeness to 0
    if not final_answer or final_answer.strip() == "":
        evaluation["completeness"] = 0

    return evaluation


def _build_history_text(
    history_log: list[dict[str, Any]], ablation: bool = False
) -> str:
    """Build formatted history text from history log.

    Args:
        history_log: List of history log entries
        ablation: If True, use ablation format (without descriptions and retrieved_tools)
    """
    if not history_log:
        return "None"

    if ablation:
        # Ablation format: no descriptions and retrieved_tools
        return "\n\n".join(
            [
                f"Round {log['round']}:\n"
                f"Selected Tools and Generated Queries:\n{str(log['selected_interface'])}\n"
                f"Collected Information:\n{log['summarized_content']}"
                for log in history_log
            ]
        )
    else:
        # Original format
        return "\n\n".join(
            [
                f"Round {log['round']}:\n"
                f"Generated Descriptions:\n{str(log['descriptions'])}\n"
                f"Retrieved Tools:\n{str(log['retrieved_tools'])}\n"
                f"Selected Tools and Generated Queries:\n{str(log['selected_interface'])}\n"
                f"Collected Information:\n{log['summarized_content']}"
                for log in history_log
            ]
        )


def _load_existing_results(result_path: str) -> list[dict[str, Any]]:
    """Load existing results from file if it exists."""
    if os.path.exists(result_path):
        try:
            with open(result_path, "r", encoding="utf-8") as file:
                results = json.load(file)
                if isinstance(results, list):
                    logger.info(
                        f"Loaded {len(results)} existing results from {result_path}"
                    )
                    return results
        except Exception as e:
            logger.warning(f"Failed to load existing results: {e}")
    return []


def _save_results(results: list[dict[str, Any]], result_path: str):
    """Save all results to file, sorted by id."""
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    results = sorted(results, key=lambda x: x["id"])
    with open(result_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)


async def process_single_task(
    data: dict[str, Any],
    search_apis: list[dict[str, str]],
    evaluation_model: str,
    judge_model: str,
    summarize_model: str,
    max_rounds: int,
    ablation: bool = True,
) -> dict[str, Any]:
    """
    Process a single task asynchronously.

    Args:
        data: Task data containing task description, golden tools, and id
        search_apis: List of available search APIs
        evaluation_model: Model being evaluated
        judge_model: Model used for final evaluation
        summarize_model: Model used for summarization
        max_rounds: Maximum number of rounds
        ablation: If True, skip description generation and use all APIs directly

    Returns:
        Metadata dictionary containing task results and evaluation
    """
    task = data["task"]
    reference_apis = data["reference_apis"]
    reference_urls = data["reference_urls"]
    reference_answer = data["reference_answer"]
    id = data["id"]

    history_log = []
    final_answer = ""

    logger.info(f"Processing Task {id}... (ablation={ablation})")

    for round_num in range(1, max_rounds + 1):
        logger.info(f"Task {id} - Round {round_num}")

        history = _build_history_text(history_log, ablation=ablation)

        if ablation:
            # ABLATION MODE: Skip description generation and tool retrieval
            # Directly select from all available APIs
            is_final_answer, selected_interface = await select_interface_ablation(
                prompt_template_path=PROMPT_SELECT_INTERFACE_ABLATION,
                round_num=round_num,
                max_rounds=max_rounds,
                task=task,
                history=history,
                all_tools=search_apis,
                evaluation_model=evaluation_model,
            )

            if is_final_answer or round_num == max_rounds:
                if isinstance(selected_interface, dict):
                    final_answer = selected_interface.get("final_answer", "")
                break

            # Use all search_apis as retrieved_tools for perform_search
            retrieved_tools = search_apis

        else:
            # ORIGINAL MODE: Generate descriptions and retrieve tools
            # 1. Generate tool descriptions or final answer
            is_final_answer, descriptions = await generate_description(
                prompt_template_path=eval_config.prompt_generate_description,
                round_num=round_num,
                max_rounds=max_rounds,
                task=task,
                history=history,
                evaluation_model=evaluation_model,
            )

            if is_final_answer or round_num == max_rounds:
                final_answer = descriptions.get("final_answer", "")
                break

            # 2. Retrieve relevant tools
            retrieved_tools = retrieve_tool(
                descriptions=descriptions,
                search_apis=search_apis,
                top_k=eval_config.top_k_tools,
            )

            # 3. Select interface and generate query
            selected_interface = await select_interface(
                prompt_template_path=eval_config.prompt_select_interface,
                round_num=round_num,
                max_rounds=max_rounds,
                task=task,
                history=history,
                retrieved_tools=retrieved_tools,
                evaluation_model=evaluation_model,
            )

        # 4. Perform search and retrieve web content
        search_urls, search_results = await perform_search(
            retrieved_tools=retrieved_tools,
            selected_interface=selected_interface,
            top_k=eval_config.top_k_search_results,
        )

        # 5. Summarize content and Update accumulated summarized content
        summarized_content = await summarize_content(
            prompt_template_path=eval_config.prompt_summarize_content,
            task=task,
            search_results=search_results,
            threshold=eval_config.summary_threshold,
            summarize_model=summarize_model,
        )
        summarized_content = summarized_content.get("summary", "")

        # 6. Record round history
        if ablation:
            round_log = {
                "round": round_num,
                "selected_interface": selected_interface,
                "search_urls": search_urls,
                "summarized_content": summarized_content,
            }
        else:
            round_log = {
                "round": round_num,
                "descriptions": descriptions,
                "retrieved_tools": [
                    {tool["name"]: tool["description"]} for tool in retrieved_tools
                ],
                "selected_interface": selected_interface,
                "search_urls": search_urls,
                "summarized_content": summarized_content,
            }
        history_log.append(round_log)

    # Evaluate performance
    evaluation = await evaluate_performance(
        prompt_template_path=eval_config.prompt_evaluation,
        task=task,
        reference_answer=reference_answer,
        final_answer=final_answer,
        judge_model=judge_model,
    )

    metadata = {
        "id": id,
        "task": task,
        "reference_apis": reference_apis,
        "reference_urls": reference_urls,
        "reference_answer": reference_answer,
        "final_answer": final_answer,
        "history_log": history_log,
        "evaluation": evaluation,
        "ablation": ablation,
    }

    logger.info(f"Task {id} completed.")
    return metadata


async def process_tasks_concurrently(
    test_data: list[dict[str, Any]],
    search_apis: list[dict[str, str]],
    evaluation_model: str,
    judge_model: str,
    summarize_model: str,
    max_rounds: int,
    result_path: str,
    concurrent: int,
    ablation: bool = True,
):
    """
    Process multiple tasks concurrently with a semaphore to limit concurrency.
    Supports resuming from existing results.

    Args:
        test_data: List of test tasks
        search_apis: List of available search APIs
        evaluation_model: Model being evaluated
        judge_model: Model used for final evaluation
        summarize_model: Model used for summarization
        max_rounds: Maximum number of rounds per task
        result_path: Path to save results
        concurrent: Maximum number of concurrent tasks
        ablation: If True, skip description generation and use all APIs directly
    """
    # Load existing results
    results = _load_existing_results(result_path)
    completed_ids = {result["id"] for result in results}

    # Filter out already completed tasks
    remaining_tasks = [data for data in test_data if data["id"] not in completed_ids]

    if len(remaining_tasks) < len(test_data):
        logger.info(
            f"Resuming from existing results: {len(results)} completed, "
            f"{len(remaining_tasks)} remaining"
        )

    if not remaining_tasks:
        logger.info("All tasks already completed!")
        return

    semaphore = asyncio.Semaphore(concurrent)

    async def process_with_semaphore(data):
        async with semaphore:
            return await process_single_task(
                data=data,
                search_apis=search_apis,
                evaluation_model=evaluation_model,
                judge_model=judge_model,
                summarize_model=summarize_model,
                max_rounds=max_rounds,
                ablation=ablation,
            )

    # Process remaining tasks concurrently with limited concurrency and progress bar
    tasks = [process_with_semaphore(data) for data in remaining_tasks]

    # Use tqdm for progress tracking
    for coro in async_tqdm.as_completed(
        tasks, total=len(tasks), desc="Processing tasks"
    ):
        try:
            result = await coro
            results.append(result)
            # Save after each result to maintain consistency
            _save_results(results, result_path)
        except Exception as e:
            logger.error(f"Task failed with error: {e}")

    logger.info(
        f"Completed {len(results)}/{len(test_data)} tasks successfully. "
        f"({len(remaining_tasks)} new, {len(completed_ids)} from previous run)"
    )


async def main_async(ablation: bool = True):
    """Main async evaluation function.

    Args:
        ablation: If True, run ablation experiment (skip description generation).
                  If False, run original evaluation.
    """
    setup_logger(eval_config.log_dir)

    train_data, test_data = prepare_data(
        single_task_path=eval_config.single_task_path,
        multi_task_path=eval_config.multi_task_path,
        train_data_path=eval_config.train_data_path,
        test_data_path=eval_config.test_data_path,
        train_ratio=eval_config.train_ratio,
        random_seed=eval_config.random_seed,
    )

    # Configuration
    evaluation_model = eval_config.evaluation_model
    judge_model = eval_config.judge_model
    summarize_model = eval_config.summarize_model
    embeddings_path = eval_config.embeddings_path
    search_api_path = eval_config.search_api_path
    cache_urls_path = eval_config.cache_urls_path
    max_rounds = eval_config.max_rounds
    concurrent = eval_config.concurrent_tasks

    # Modify result path for ablation experiment
    if ablation:
        model_name = evaluation_model[evaluation_model.rfind("/") + 1 :]
        result_path = f"{eval_config.results_dir}/{model_name}-wo-description.json"
    else:
        model_name = evaluation_model[evaluation_model.rfind("/") + 1 :]
        result_path = f"{eval_config.results_dir}/{model_name}-RL.json"

    logger.info(f"Ablation mode: {ablation}")
    logger.info(f"Evaluation model: {evaluation_model}")
    logger.info(f"Judge model: {judge_model}")
    logger.info(f"Summarize model: {summarize_model}")
    logger.info(f"Result save path: {result_path}")
    logger.info(f"Max concurrent tasks: {concurrent}")

    # Load local model based on evaluation_model config
    if "Qwen3-4B" in evaluation_model:
        load_local_model("../GRPO/models/Qwen3-4B-GRPO-600")
    elif "Qwen3-8B" in evaluation_model:
        load_local_model("../GRPO/models/Qwen3-8B-GRPO-600")
    elif "Qwen3-14B" in evaluation_model:
        load_local_model("../GRPO/models/Qwen3-14B-GRPO-600")
    else:
        raise ValueError(f"Unsupported evaluation model: {evaluation_model}")

    # Load search APIs
    with open(search_api_path, "r", encoding="utf-8") as file:
        search_apis = json.load(file)
    logger.info(f"Loaded {len(search_apis)} search APIs")

    # Load URL cache
    logger.info("Loading URL cache...")
    load_url_cache(cache_urls_path)
    logger.info("URL cache loaded successfully")

    if not ablation:
        # Only load API embeddings for non-ablation mode
        logger.info("Loading API embeddings cache...")
        load_api_embeddings(embeddings_path, search_apis)
        logger.info("API embeddings loaded successfully")

    # Process all tasks concurrently
    await process_tasks_concurrently(
        test_data=test_data,
        search_apis=search_apis,
        evaluation_model=evaluation_model,
        judge_model=judge_model,
        summarize_model=summarize_model,
        max_rounds=max_rounds,
        result_path=result_path,
        concurrent=concurrent,
        ablation=ablation,
    )

    logger.info("Evaluation completed successfully")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Run evaluation with optional ablation experiment"
    )
    parser.add_argument(
        "--no-ablation",
        action="store_true",
        help="Run original evaluation instead of ablation experiment",
    )
    args = parser.parse_args()

    ablation = not args.no_ablation
    asyncio.run(main_async(ablation=ablation))


if __name__ == "__main__":
    main()
