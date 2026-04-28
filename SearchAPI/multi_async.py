"""
Standalone async crawler script for batch URL crawling.
This script can be run independently to crawl URLs from a corpus file.

Usage:
    python async_crawler.py --corpus_path data/corpus_multi.json --concurrent 10
"""

import argparse
import asyncio
import json
import os
import re
from urllib.parse import urljoin, urlparse

import httpx
from tqdm import tqdm

from config import api_config, eval_config


class AsyncWebCrawler:
    """Async version of WebCrawler for parallel URL processing."""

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

    async def crawl(self, client: httpx.AsyncClient, url: str, level: int = -1):
        """Crawl a single URL and cache the result."""
        if url in self.cache:
            return

        domain = urlparse(url).netloc
        content = await self.fetch_page(client, url)
        outlinks = self.extract_links(content, url, domain)
        await self._save_to_cache(domain, url, content, level, outlinks)


async def crawl_urls_batch(
    urls: set[str],
    jina_api_key: str,
    cache_file: str,
    concurrent: int = 10,
) -> dict[str, str]:
    """
    Crawl multiple URLs in parallel and return the cache.

    Args:
        urls: Set of URLs to crawl
        jina_api_key: Jina API key for authentication
        cache_file: Path to cache file
        concurrent: Number of concurrent crawl operations

    Returns:
        Dictionary mapping URLs to their content
    """
    crawler = AsyncWebCrawler(jina_api_key, cache_file)

    # Filter out already cached URLs
    urls_to_crawl = [url for url in urls if url not in crawler.cache]

    if not urls_to_crawl:
        print("All URLs already cached!")
        return crawler.cache

    print(f"URLs to crawl: {len(urls_to_crawl)}/{len(urls)}")

    # Setup HTTP client with auth
    headers = {
        "Authorization": f"Bearer {jina_api_key}",
        "Content-Type": "application/json",
    }

    semaphore = asyncio.Semaphore(concurrent)

    async def bounded_crawl(url: str):
        async with semaphore:
            async with httpx.AsyncClient(headers=headers) as client:
                await crawler.crawl(client, url)

    tasks = [bounded_crawl(url) for url in urls_to_crawl]

    for coro in tqdm(
        asyncio.as_completed(tasks),
        total=len(tasks),
        desc="Crawling URLs",
    ):
        try:
            await coro
        except Exception as e:
            print(f"\n✗ Failed to crawl URL: {e}")
            # Continue with other URLs

    return crawler.cache


async def main_async(args):
    """Main async function."""
    # Load corpus
    print(f"Loading corpus from: {args.corpus_path}")
    with open(args.corpus_path, "r", encoding="utf-8") as file:
        corpus = json.load(file)

    # Extract URLs from corpus
    url_to_crawl = set()
    for item in corpus:
        urls = item.get("urls", []) if isinstance(item, dict) else item
        for url in urls:
            url_to_crawl.add(url)

    print(f"Total unique URLs in corpus: {len(url_to_crawl)}")

    # Crawl URLs
    cache = await crawl_urls_batch(
        urls=url_to_crawl,
        jina_api_key=api_config.jina_api_key,
        cache_file=args.cache_file,
        concurrent=args.concurrent,
    )

    print(f"\n✓ Crawling completed!")
    print(f"Total cached URLs: {len(cache)}")
    print(f"Cache saved to: {args.cache_file}")


def main():
    parser = argparse.ArgumentParser(description="Async URL crawler for corpus URLs")
    parser.add_argument(
        "--corpus_path",
        default="corpus_multi.json",
        type=str,
        help="Path to corpus file containing URLs",
    )
    parser.add_argument(
        "--cache_file",
        default=None,
        type=str,
        help="Path to cache file (default: from config)",
    )
    parser.add_argument(
        "--concurrent",
        default=10,
        type=int,
        help="Number of concurrent crawl operations",
    )

    args = parser.parse_args()

    # Use default cache file from config if not specified
    if args.cache_file is None:
        args.cache_file = eval_config.cache_urls_path

    # Run async main
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
