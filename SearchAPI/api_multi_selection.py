import argparse
import asyncio
import json
import logging
import os
import random
import requests
from urllib.parse import urlparse

from tqdm import tqdm

from config import api_config, eval_config
from webpage_crawler import WebCrawler
from utils import generate_response_with_retry, generate_response_async_with_retry

# Suppress verbose logging from HTTP libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)


def load_apis(api_file: str) -> list[dict]:
    """Load API list from JSON file."""
    with open(api_file, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_json_response(response: str) -> list:
    response = response.strip()

    if response.startswith("```"):
        lines = response.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        response = "\n".join(lines).strip()

    try:
        return json.loads(response)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON response: {response}...")


def generate_combinations(tool_list: list[dict], prompt_template: str) -> list[dict]:
    prompt = prompt_template.replace("{tool_list}", str(tool_list))
    response = generate_response_with_retry(
        model=eval_config.judge_model, prompt=prompt
    )
    response = parse_json_response(response)
    if not isinstance(response, list):
        raise ValueError(f"Failed to parse response as JSON: {response}")
    return response


async def generate_keywords_async(
    apis: list[dict], scenario: str, prompt_template: str
) -> list[str]:
    """Generate search keywords based on APIs and scenario asynchronously."""
    prompt = prompt_template.replace("{apis}", str(apis)).replace(
        "{scenario}", scenario
    )
    response = await generate_response_async_with_retry(
        model=eval_config.judge_model, prompt=prompt
    )
    response = parse_json_response(response)
    if (
        not isinstance(response, dict)
        or "keywords" not in response
        or not isinstance(response["keywords"], list)
    ):
        raise ValueError(f"Failed to parse keywords response: {response}")
    return response["keywords"]


def get_search_results(query: str) -> str:
    """Search for a keyword in a specific domain using Serper API and return top-1 URL."""
    payload = json.dumps({"q": query})
    headers = {
        "X-API-KEY": api_config.serper_api_key,
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(api_config.serper_url, headers=headers, data=payload)
        response.raise_for_status()
        result = response.json()
        if "organic" in result and len(result["organic"]) > 0:
            return result["organic"]
        return []
    except Exception as e:
        return []


async def collect_urls_async(
    combination: dict, tool_list: list[dict], keyword_formulation_prompt_template: str
) -> list[str]:
    """Generate keywords and collect URLs for a given API combination asynchronously."""
    apis = []
    for api in combination["apis"]:
        for tool in tool_list:
            if tool["name"] == api:
                apis.append(tool)
                break
    scenario = combination["scenario"]
    keywords = await generate_keywords_async(
        apis, scenario, keyword_formulation_prompt_template
    )
    all_urls = []

    for keyword in keywords:
        urls = []
        domains = [api["domain"] for api in apis]
        for _ in range(len(domains)):
            if len(domains) == 1:
                domain_query = f"site:{list(domains)[0]}"
            else:
                domain_query = " OR ".join([f"site:{domain}" for domain in domains])

            search_query = f"{keyword} {domain_query}"
            results = get_search_results(search_query)
            if not results:
                break

            for result in results:
                url = result.get("link", "")
                if not url:
                    continue

                result_domain = urlparse(url).netloc
                if result_domain in domains:
                    domains.remove(result_domain)
                    urls.append(url)

            if len(domains) == 0:
                break
        all_urls += urls

    return all_urls


async def collect_urls_batch(
    combinations: list[dict],
    tool_list: list[dict],
    keyword_formulation_prompt_template: str,
    concurrent: int,
    corpus_path: str,
):
    """Collect URLs for multiple combinations in parallel."""
    corpus = []
    if os.path.exists(corpus_path):
        with open(corpus_path, "r", encoding="utf-8") as file:
            corpus = json.load(file)
    scenarios = [item["scenario"] for item in corpus]

    remaining_combinations = []
    for combo in combinations:
        scenario = combo["scenario"]
        if scenario and scenario not in scenarios:
            remaining_combinations.append(combo)

    semaphore = asyncio.Semaphore(concurrent)

    async def bounded_collect(combination: dict) -> tuple[str, list[str]]:
        async with semaphore:
            scenario = combination["scenario"]
            urls = await collect_urls_async(
                combination, tool_list, keyword_formulation_prompt_template
            )
            return scenario, urls

    tasks = [bounded_collect(combo) for combo in remaining_combinations]

    for coro in tqdm(
        asyncio.as_completed(tasks),
        initial=len(corpus),
        total=len(combinations),
        desc="Collecting URLs",
    ):
        try:
            scenario, urls = await coro
            corpus.append({"scenario": scenario, "urls": urls})
        except Exception as e:
            raise e

        with open(corpus_path, "w", encoding="utf-8") as file:
            json.dump(corpus, file, ensure_ascii=False, indent=4)

    return corpus


async def generate_tasks_async(
    model: str, prompt_template: str, webpages: list[str]
) -> dict:
    MAX_CONTENT_LENGTH = 128000
    MAX_SINGLE_WEBPAGE_LENGTH = 10240
    webpages_content = ""
    for index, webpage in enumerate(webpages, start=1):
        webpages_content += f"Webpage {index}:\n{webpage[:MAX_SINGLE_WEBPAGE_LENGTH]}\n"
    webpages_content = webpages_content[:MAX_CONTENT_LENGTH]

    prompt = prompt_template.replace("{webpages}", webpages_content)
    response = await generate_response_async_with_retry(
        model=model,
        prompt=prompt,
    )
    response = parse_json_response(response)
    if not isinstance(response, dict):
        raise ValueError(f"Failed to parse response as JSON: {response}")
    return response


async def generate_tasks_batch(
    model: str,
    prompt_template: str,
    corpus: list[list[str]],
    cache: dict[str, str],
    apis: dict[str, str],
    output_path: str,
    concurrent: int,
) -> list[dict]:
    existing_results = []
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as file:
            existing_results = json.load(file)

    semaphore = asyncio.Semaphore(concurrent)

    async def bounded_generate(urls: list[str]) -> dict:
        async with semaphore:
            webpages = []
            for url in urls:
                if cache.get(url) is not None:
                    webpages.append(cache[url])
            result = await generate_tasks_async(model, prompt_template, webpages)
            result["reference_urls"] = urls
            names = set()
            for url in urls:
                domain = urlparse(url).netloc
                if apis.get(domain):
                    names.add(apis[domain])
            result["reference_apis"] = list(names)
            return result

    tasks = [bounded_generate(urls) for urls in corpus]

    results = []
    for coro in tqdm(
        asyncio.as_completed(tasks),
        total=len(tasks),
        desc="Generating tasks",
    ):
        try:
            result = await coro
            results.append(result)
            all_results = existing_results + results
            with open(output_path, "w", encoding="utf-8") as file:
                json.dump(all_results, file, ensure_ascii=False, indent=4)
        except Exception as e:
            print(f"✗ Failed to generate task: {e}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Generate task instructions")
    parser.add_argument(
        "--tool_selection_prompt_template_path",
        default="prompts/tool_selection.txt",
        type=str,
        help="Path to the tool selection prompt template",
    )
    parser.add_argument(
        "--keyword_formulation_prompt_template_path",
        default="prompts/keyword_formulation.txt",
        type=str,
        help="Path to the keyword formulation prompt template",
    )
    parser.add_argument(
        "--task_generation_prompt_template_path",
        default="prompts/task_generation.txt",
        type=str,
        help="Path to the task generation prompt template",
    )
    parser.add_argument(
        "--selected_combinations_path",
        default="data/selected_combinations.json",
        type=str,
        help="Path to save selected API combinations",
    )
    parser.add_argument(
        "--corpus_path",
        default="data/corpus_multi.json",
        type=str,
        help="Path to save the generated corpus",
    )
    parser.add_argument(
        "--generated_tasks_path",
        default="data/generated_tasks_multi.json",
        type=str,
        help="Output path for generated tasks",
    )
    parser.add_argument(
        "--concurrent",
        default=100,
        type=int,
        help="Number of concurrent task generations",
    )
    parser.add_argument(
        "--num_combinations",
        default=200,
        type=int,
        help="Target number of API combinations to generate",
    )

    args = parser.parse_args()

    # Step 1: Generate API combinations
    with open(args.tool_selection_prompt_template_path, "r", encoding="utf-8") as file:
        combination_selection_prompt_template = file.read()
    tool_list = load_apis(eval_config.search_api_path)
    tool_list = [
        {"name": tool["name"], "description": tool["description"]} for tool in tool_list
    ]

    if os.path.exists(args.selected_combinations_path):
        with open(args.selected_combinations_path, "r", encoding="utf-8") as file:
            all_combinations = json.load(file)
    else:
        all_combinations = []

    with tqdm(
        total=args.num_combinations,
        desc="Generating combinations",
        initial=len(all_combinations),
    ) as pbar:
        while len(all_combinations) < args.num_combinations:
            random.shuffle(tool_list)
            try:
                response = generate_combinations(
                    tool_list=tool_list,
                    prompt_template=combination_selection_prompt_template,
                )
                if response and isinstance(response, list):
                    all_combinations.extend(response)
                    with open(
                        args.selected_combinations_path, "w", encoding="utf-8"
                    ) as file:
                        json.dump(all_combinations, file, ensure_ascii=False, indent=4)
                    pbar.update(len(response))
            except Exception as e:
                raise e

    if len(all_combinations) > args.num_combinations:
        all_combinations = all_combinations[: args.num_combinations]
        with open(args.selected_combinations_path, "w", encoding="utf-8") as file:
            json.dump(all_combinations, file, ensure_ascii=False, indent=4)

    # Step 2: Collect URLs
    tool_list = load_apis(eval_config.search_api_path)
    with open(
        args.keyword_formulation_prompt_template_path, "r", encoding="utf-8"
    ) as file:
        keyword_formulation_prompt_template = file.read()
    with open(args.selected_combinations_path, "r", encoding="utf-8") as file:
        combinations = json.load(file)

    print(f"Collecting URLs for {len(combinations)} combinations")
    print(f"Concurrency: {args.concurrent}")

    asyncio.run(
        collect_urls_batch(
            combinations=combinations,
            tool_list=tool_list,
            keyword_formulation_prompt_template=keyword_formulation_prompt_template,
            concurrent=args.concurrent,
            corpus_path=args.corpus_path,
        )
    )

    # Step 3: Task Generation
    with open(args.task_generation_prompt_template_path, "r", encoding="utf-8") as file:
        task_generation_prompt_template = file.read()
    cache = {}
    with open(eval_config.cache_urls_path, "r", encoding="utf-8") as file:
        for line in file:
            data = json.loads(line)
            cache[data["url"]] = data["content"]
    with open(args.corpus_path, "r", encoding="utf-8") as file:
        corpus = json.load(file)
    corpus = [item["urls"] for item in corpus]

    crawler = WebCrawler(
        root_url="",
        jina_api_key=api_config.jina_api_key,
        cache_file=eval_config.cache_urls_path,
    )
    url_to_crawl = set()
    for urls in corpus:
        for url in urls:
            if cache.get(url) is None:
                url_to_crawl.add(url)
    for url in tqdm(url_to_crawl, desc="Crawling URLs", total=len(url_to_crawl)):
        crawler.crawl(url=url, level=-1)

    existing_tasks = []
    completed_url_sets = set()
    if os.path.exists(args.generated_tasks_path):
        with open(args.generated_tasks_path, "r", encoding="utf-8") as file:
            existing_tasks = json.load(file)
        for task in existing_tasks:
            if "reference_urls" in task:
                completed_url_sets.add(frozenset(task["reference_urls"]))

    remaining_corpus = []
    for urls in corpus:
        url_set = frozenset(urls)
        if url_set not in completed_url_sets:
            remaining_corpus.append(urls)

    print(f"Generating tasks using {eval_config.judge_model}")
    print(f"Total tasks: {len(corpus)}")
    print(f"Completed: {len(existing_tasks)}")
    print(f"Remaining: {len(remaining_corpus)}")
    print(f"Concurrency: {args.concurrent}")

    if not remaining_corpus:
        print("All tasks already generated!")
        generated_tasks_list = existing_tasks
    else:
        apis = load_apis(eval_config.search_api_path)
        apis = {api["domain"]: api["name"] for api in apis}
        new_tasks = asyncio.run(
            generate_tasks_batch(
                model=eval_config.judge_model,
                prompt_template=task_generation_prompt_template,
                corpus=remaining_corpus,
                cache=cache,
                apis=apis,
                output_path=args.generated_tasks_path,
                concurrent=args.concurrent,
            )
        )
        generated_tasks_list = existing_tasks + new_tasks

    print(f"\nGenerated {len(generated_tasks_list)}/{len(corpus)} tasks")
    print(f"Saved to: {args.generated_tasks_path}")


if __name__ == "__main__":
    main()
