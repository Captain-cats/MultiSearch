"""
Async version of api_single_selection.py for Step 1: Build corpus
This version uses async/await for parallel corpus building across multiple APIs.
"""

import argparse
import asyncio
import json
import logging
import os
import random
import re
from urllib.parse import urljoin, urlparse

import httpx
from tqdm import tqdm

from config import api_config, eval_config

# Suppress verbose logging
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

# Set random seed for reproducibility
random.seed(42)


def load_apis(api_file: str) -> list[dict]:
    """Load API list from JSON file."""
    with open(api_file, "r", encoding="utf-8") as f:
        return json.load(f)


def load_completed_apis(corpus_path: str) -> set[str]:
    """Load completed API domains from corpus file."""
    if not os.path.exists(corpus_path):
        return set()
    with open(corpus_path, "r", encoding="utf-8") as file:
        corpus = json.load(file)
    completed_domains = set()
    for item in corpus:
        for url in item:
            domain = urlparse(url).netloc
            completed_domains.add(domain)
    return completed_domains


class AsyncWebCrawler:
    """Async version of WebCrawler for parallel processing."""

    def __init__(self, jina_api_key: str, cache_file: str):
        self.jina_api_key = jina_api_key
        self.cache_file = cache_file
        self.cache = {}
        self.cache_lock = asyncio.Lock()
        self._load_cache()

    def _load_cache(self):
        """Load all cached URLs from JSONL file."""
        if not os.path.exists(self.cache_file):
            return

        with open(self.cache_file, "r", encoding="utf-8") as file:
            for line in file:
                data = json.loads(line)
                self.cache[data["url"]] = data

    async def _save_to_cache(
        self, domain: str, url: str, content: str, level: int, outlinks: list[str]
    ):
        """Thread-safe cache saving."""
        data = {
            "domain": domain,
            "url": url,
            "content": content,
            "level": level,
            "outlinks": outlinks,
        }

        async with self.cache_lock:
            # Update in-memory cache
            self.cache[url] = data
            # Append to file
            with open(self.cache_file, "a", encoding="utf-8") as file:
                file.write(json.dumps(data, ensure_ascii=False) + "\n")

    def is_valid_url(self, url: str, domain: str) -> bool:
        """Check if URL is valid and belongs to the specified domain."""
        if not url or not isinstance(url, str):
            return False

        try:
            parsed = urlparse(url)
            if parsed.scheme not in ["http", "https"]:
                return False
            if parsed.netloc != domain:
                return False

            path = parsed.path.lower()
            excluded_extensions = (
                ".pdf",
                ".jpg",
                ".jpeg",
                ".png",
                ".gif",
                ".zip",
                ".svg",
                ".css",
                ".js",
                ".ico",
                ".woff",
                ".woff2",
                ".ttf",
                ".eot",
                ".mp4",
                ".mp3",
                ".avi",
                ".mov",
                ".wmv",
                ".flv",
                ".mkv",
                ".doc",
                ".docx",
                ".xls",
                ".xlsx",
                ".ppt",
                ".pptx",
                ".rar",
                ".7z",
                ".tar",
                ".gz",
                ".bz2",
                ".exe",
                ".dmg",
                ".pkg",
                ".deb",
                ".rpm",
            )

            for ext in excluded_extensions:
                if path.endswith(ext):
                    return False

            return True
        except Exception:
            return False

    async def fetch_page(
        self, client: httpx.AsyncClient, url: str, max_retries: int = 5
    ) -> str:
        """Fetch page content using Jina Reader API with retry."""
        for attempt in range(max_retries):
            try:
                response = await client.post("https://r.jina.ai/", json={"url": url})
                response.raise_for_status()
                content = response.text

                if "Warning: Target URL returned error" in content:
                    raise ValueError("Target URL returned error")

                return content
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = attempt + 1
                    await asyncio.sleep(wait_time)
                else:
                    return ""
        return ""

    def extract_links(
        self, markdown_content: str, base_url: str, domain: str
    ) -> list[str]:
        """Extract valid links from Jina Reader markdown format."""
        if not markdown_content:
            return []

        links = set()
        pattern = r'\[([^\]]+)\]\(([^)\s]+)(?:\s+"([^"]+)")?\)'
        matches = re.findall(pattern, markdown_content)

        for text, url, title in matches:
            if text.strip() == "" or "(" in url or ")" in url:
                continue

            url = url.strip()
            if not url or url.startswith(
                ("javascript:", "mailto:", "tel:", "#", "data:")
            ):
                continue

            if not url.startswith(("http://", "https://")):
                full_url = urljoin(base_url, url)
            else:
                full_url = url

            full_url = full_url.split("#")[0].split("?")[0]

            if full_url and self.is_valid_url(full_url, domain):
                links.add(full_url)

        return list(links)

    async def crawl(self, client: httpx.AsyncClient, url: str, level: int, domain: str):
        """Crawl a single URL and cache the result."""
        if url in self.cache:
            return

        content = await self.fetch_page(client, url)
        outlinks = self.extract_links(content, url, domain)
        await self._save_to_cache(domain, url, content, level, outlinks)

    async def random_walk(
        self, client: httpx.AsyncClient, root_url: str, domain: str, walk_length: int
    ) -> list[str]:
        """Perform a random walk starting from root_url."""
        path = [root_url]

        for _ in range(walk_length):
            expand_url = random.choice(path)
            expand_data = self.cache.get(expand_url, {})

            outlinks = expand_data.get("outlinks", [])
            if not outlinks:
                continue

            available_links = [url for url in outlinks if url not in path]
            if not available_links:
                continue

            next_url = random.choice(available_links)
            if next_url not in self.cache:
                await self.crawl(client, next_url, expand_data["level"] + 1, domain)
            path.append(next_url)

        return path[1:]  # Remove root URL

    async def build_corpus_for_api(
        self,
        client: httpx.AsyncClient,
        api: dict,
        corpus_distribution: dict[int, int],
    ) -> list[list[str]]:
        """Build corpus for a single API."""
        root_url = api["url"]
        domain = urlparse(root_url).netloc

        # Crawl root URL first
        await self.crawl(client, root_url, level=0, domain=domain)

        # Perform random walks
        corpus = []
        for walk_length, num_samples in corpus_distribution.items():
            for _ in range(num_samples):
                path = await self.random_walk(client, root_url, domain, walk_length)
                if path:
                    corpus.append(path)

        return corpus


async def build_corpus_batch(
    apis: list[dict],
    corpus_distribution: dict[int, int],
    corpus_path: str,
    jina_api_key: str,
    cache_file: str,
    concurrent: int = 5,
):
    """Build corpus for multiple APIs in parallel."""
    # Load existing corpus
    existing_corpus = []
    if os.path.exists(corpus_path):
        with open(corpus_path, "r", encoding="utf-8") as file:
            existing_corpus = json.load(file)

    # Initialize crawler
    crawler = AsyncWebCrawler(jina_api_key, cache_file)

    # Setup HTTP client with auth
    headers = {
        "Authorization": f"Bearer {jina_api_key}",
        "Content-Type": "application/json",
    }

    semaphore = asyncio.Semaphore(concurrent)

    async def bounded_build(api: dict) -> list[list[str]]:
        async with semaphore:
            async with httpx.AsyncClient(headers=headers) as client:
                return await crawler.build_corpus_for_api(
                    client, api, corpus_distribution
                )

    tasks = [bounded_build(api) for api in apis]

    all_corpus = existing_corpus.copy()

    for coro in tqdm(
        asyncio.as_completed(tasks),
        total=len(tasks),
        desc="Building corpus",
    ):
        try:
            corpus = await coro
            all_corpus.extend(corpus)
            # Save incrementally
            with open(corpus_path, "w", encoding="utf-8") as file:
                json.dump(all_corpus, file, ensure_ascii=False, indent=4)
        except Exception as e:
            print(f"\n✗ Failed to build corpus: {e}")
            # Continue with other APIs

    return all_corpus


async def main_async(args):
    """Main async function."""
    print(f"Using random seed: {args.seed}")
    random.seed(args.seed)

    # Load APIs
    print(f"Loading APIs from: {eval_config.search_api_path}")
    apis = load_apis(eval_config.search_api_path)
    print(f"Loaded {len(apis)} APIs")

    # Select APIs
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

    # Use random.sample instead of random.choices to avoid duplicates
    must_include_apis = [api for api in apis if api["name"] in must_include]
    other_apis = [api for api in apis if api["name"] not in must_include]

    # Sample without replacement
    num_to_select = min(args.number - len(must_include_apis), len(other_apis))
    selected_apis = random.sample(other_apis, k=num_to_select)
    selected_apis += must_include_apis

    # Filter out completed APIs
    completed_domains = load_completed_apis(args.corpus_path)
    remaining_apis = [
        api for api in selected_apis if api["domain"] not in completed_domains
    ]

    print(
        f"Selected: {len(selected_apis)}, Completed: {len(completed_domains)}, Remaining: {len(remaining_apis)}"
    )

    if not remaining_apis:
        print("All APIs already completed!")
        return

    # Corpus distribution
    corpus_distribution = {
        1: 1,
        2: 1,
        3: 1,
        4: 1,
        5: 1,
    }

    # Build corpus in parallel
    await build_corpus_batch(
        apis=remaining_apis,
        corpus_distribution=corpus_distribution,
        corpus_path=args.corpus_path,
        jina_api_key=api_config.jina_api_key,
        cache_file=eval_config.cache_urls_path,
        concurrent=args.concurrent,
    )

    print(f"\n✓ Corpus building completed!")
    print(f"Saved to: {args.corpus_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Build corpus for single API selection (async version)"
    )
    parser.add_argument(
        "--corpus_path",
        default="data/corpus_single.json",
        type=str,
        help="Output path for corpus",
    )
    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--number",
        default=200,
        type=int,
        help="Number of APIs to select",
    )
    parser.add_argument(
        "--concurrent",
        default=10,
        type=int,
        help="Number of concurrent API processing",
    )

    args = parser.parse_args()

    # Run async main
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
