import argparse
import asyncio
import json
import logging
import os
import random
from urllib.parse import urlparse

from tqdm import tqdm

from webpage_crawler import WebCrawler
from config import api_config, eval_config
from utils import generate_response_async_with_retry

# Suppress verbose logging from HTTP libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)


def load_apis(api_file: str) -> list[dict]:
    """Load API list from JSON file."""
    with open(api_file, "r", encoding="utf-8") as f:
        return json.load(f)


def load_completed_apis(corpus_path: str) -> list[str]:
    """Load completed API names from progress file."""
    if not os.path.exists(corpus_path):
        return []
    with open(corpus_path, "r", encoding="utf-8") as file:
        corpus = json.load(file)
    completed_apis = set()
    for item in corpus:
        for url in item:
            domain = urlparse(url).netloc
            completed_apis.add(domain)
    return list(completed_apis)


def parse_json_response(response: str) -> dict:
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
    # Load existing results to support incremental saving
    existing_results = []
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as file:
            existing_results = json.load(file)

    semaphore = asyncio.Semaphore(concurrent)

    async def bounded_generate(apis: dict[str, str], urls: list[str]) -> dict:
        async with semaphore:
            webpages = [cache[url] for url in urls]
            result = await generate_tasks_async(model, prompt_template, webpages)
            result["reference_urls"] = urls
            names = set()
            for url in urls:
                domain = urlparse(url).netloc
                if apis.get(domain):
                    names.add(apis[domain])
            result["reference_apis"] = list(names)
            return result

    tasks = [bounded_generate(apis, urls) for urls in corpus]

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
    parser = argparse.ArgumentParser(
        description="Randomly select one API from each category"
    )
    parser.add_argument(
        "--corpus_path",
        default="data/corpus_single.json",
        type=str,
        help="Output path for selected urls",
    )
    parser.add_argument(
        "--generated_tasks_path",
        default="data/generated_tasks_single.json",
        type=str,
        help="Output path for generated tasks",
    )
    parser.add_argument(
        "--prompt_template_path",
        default="prompts/task_generation.txt",
        type=str,
        help="Path to the prompt template file",
    )
    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--number", default=200, type=int, help="Number of APIs to select randomly"
    )
    parser.add_argument(
        "--concurrent",
        default=100,
        type=int,
        help="Number of concurrent task generations",
    )

    args = parser.parse_args()

    random.seed(args.seed)
    print(f"Using random seed: {args.seed}")

    print(f"Loading APIs from: {eval_config.search_api_path}")
    apis = load_apis(eval_config.search_api_path)
    print(f"Loaded {len(apis)} APIs")

    must_include = [
        "Wikipedia",
        "Nature",
        "Stack Overflow",
        "GitHub",
        "arXiv",
        "Amazon",
        "IMDb",
        "Goodreads",
        "Medium",
        "BBC News",
    ]
    selected_apis = random.sample(apis, k=args.number - len(must_include))
    selected_apis += [api for api in apis if api["name"] in must_include]

    crawler = WebCrawler(
        root_url="",
        jina_api_key=api_config.jina_api_key,
        cache_file=eval_config.cache_urls_path,
    )

    # CORPUS_DISTRIBUTION = {num_pages: num_samples}
    CORPUS_DISTRIBUTION = {
        1: 1,
        2: 1,
        3: 1,
        4: 1,
        5: 1,
    }

    # Step 1: Build corpus with resume capability
    completed_apis = load_completed_apis(corpus_path=args.corpus_path)
    remaining_apis = [
        api for api in selected_apis if api["domain"] not in completed_apis
    ]

    for api in tqdm(
        remaining_apis,
        desc="Single",
        initial=len(completed_apis),
        total=len(selected_apis),
    ):
        try:
            crawler.reset(root_url=api["url"])
            crawler.build_corpus(
                corpus_distribution=CORPUS_DISTRIBUTION,
                filename=args.corpus_path,
            )
        except Exception as e:
            print(f"Failed to build corpus for {api['name']}")
            raise e

    # Step 2: Generate tasks
    with open(args.prompt_template_path, "r", encoding="utf-8") as file:
        task_generation_prompt_template = file.read()
    cache = {}
    with open(eval_config.cache_urls_path, "r", encoding="utf-8") as file:
        for line in file:
            data = json.loads(line)
            cache[data["url"]] = data["content"]
    with open(args.corpus_path, "r", encoding="utf-8") as file:
        corpus = json.load(file)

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
