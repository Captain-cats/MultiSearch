import json
import logging
import os
import random
import re
import time
from urllib.parse import urljoin, urlparse

import requests

# Set random seed for reproducibility
random.seed(42)


class WebCrawler:
    def __init__(
        self, root_url: str, jina_api_key: str, cache_file: str, delay: float = 1.0
    ):
        self.root_url = root_url
        self.delay = delay
        self.jina_api_key = jina_api_key
        self.cache_file = cache_file
        self.domain = urlparse(root_url).netloc

        self.cache = {}
        self.session = requests.Session()

        if jina_api_key:
            self.session.headers.update(
                {
                    "Authorization": f"Bearer {jina_api_key}",
                    "Content-Type": "application/json",
                }
            )
        else:
            raise ValueError("Jina API key must be provided")

        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
        self._load_from_cache()

    def _load_from_cache(self):
        """Load cached URLs from JSONL file"""
        if not os.path.exists(self.cache_file):
            return

        with open(self.cache_file, "r", encoding="utf-8") as file:
            for line in file:
                data = json.loads(line)
                if data["domain"] == self.domain:
                    self.cache[data["url"]] = data

    def reset(self, root_url: str):
        """Reset crawler for a new root URL"""
        self.root_url = root_url
        self.domain = urlparse(root_url).netloc
        self.cache.clear()
        self._load_from_cache()
        # logging.info(f"Crawler reset for domain: {self.domain}")

    def _save_to_cache(
        self, domain: str, url: str, content: str, level: int, outlinks: list[str]
    ):
        """Append a URL with full info to cache file"""
        data = {
            "domain": domain,
            "url": url,
            "content": content,
            "level": level,
            "outlinks": outlinks,
        }
        with open(self.cache_file, "a", encoding="utf-8") as file:
            file.write(json.dumps(data, ensure_ascii=False) + "\n")
        self.cache[url] = data

    def is_valid_url(self, url: str) -> bool:
        """Check if URL is valid and belongs to same domain"""
        if not url or not isinstance(url, str):
            return False

        try:
            parsed = urlparse(url)
            if parsed.scheme not in ["http", "https"]:
                return False
            if parsed.netloc != self.domain:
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
        except Exception as e:
            return False

    def fetch_page(self, url: str, max_retries: int = 5) -> str:
        """Fetch page content using Jina Reader API with caching and retry"""
        for attempt in range(max_retries):
            try:
                response = self.session.post("https://r.jina.ai/", json={"url": url})
                response.raise_for_status()
                content = response.text

                if "Warning: Target URL returned error" in content:
                    raise ValueError("Target URL returned error")

                return content
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = attempt + 1
                    logging.warning(
                        f"Retry {attempt + 1}/{max_retries} for {url} after {wait_time}s"
                    )
                    time.sleep(wait_time)
                else:
                    logging.error(
                        f"Error fetching {url} after {max_retries} attempts: {e}"
                    )
                    return ""
        return ""

    def extract_links(self, markdown_content: str, base_url: str) -> list[str]:
        """Extract links from Jina Reader markdown format"""
        if not markdown_content:
            return []

        links = set()
        pattern = r'\[([^\]]+)\]\(([^)\s]+)(?:\s+"([^"]+)")?\)'
        matches = re.findall(pattern, markdown_content)

        for text, url, title in matches:
            if text.strip() == "":
                continue
            if "(" in url or ")" in url:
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

            if full_url and self.is_valid_url(full_url):
                links.add(full_url)

        return list(links)

    def crawl(self, url: str, level: int):
        if url in self.cache:
            return

        domain = urlparse(url).netloc
        content = self.fetch_page(url)
        outlinks = self.extract_links(content, url)
        self._save_to_cache(
            domain=domain, url=url, content=content, level=level, outlinks=outlinks
        )

    def random_walk(self, root_url: str, walk_length: int) -> list[str]:
        path = [root_url]

        for _ in range(walk_length):
            expand_url = random.choice(path)
            expand_url = self.cache.get(expand_url, {})

            outlinks = expand_url.get("outlinks", [])
            if not outlinks:
                continue

            available_links = [url for url in outlinks if url not in path]
            if not available_links:
                continue

            next_url = random.choice(available_links)
            if next_url not in self.cache:
                self.crawl(next_url, level=expand_url["level"] + 1)
            path.append(next_url)

        # Remove the root URL from the path
        return path[1:]

    def build_corpus(self, corpus_distribution: dict[int, int], filename: str):
        self.crawl(self.root_url, level=0)
        corpus = []
        for walk_length, num_samples in corpus_distribution.items():
            for _ in range(num_samples):
                path = self.random_walk(self.root_url, walk_length)
                if path:
                    corpus.append(path)

        if os.path.exists(filename):
            with open(filename, "r", encoding="utf-8") as file:
                raw = json.load(file)
            corpus += raw

        with open(filename, "w", encoding="utf-8") as file:
            json.dump(corpus, file, ensure_ascii=False, indent=4)


def main():
    ROOT_URL = "https://en.wikipedia.org/"
    DELAY = 1.0
    JINA_API_KEY = ""
    CACHE_FILE = "data/cache_urls.jsonl"
    CORPUS_DISTRIBUTION = {
        1: 1,
        2: 1,
        3: 1,
        4: 1,
        5: 1,
    }
    CORPUS_FILE = "data/corpus.json"

    crawler = WebCrawler(
        root_url=ROOT_URL,
        delay=DELAY,
        jina_api_key=JINA_API_KEY,
        cache_file=CACHE_FILE,
    )

    crawler.build_corpus(CORPUS_DISTRIBUTION, CORPUS_FILE)


if __name__ == "__main__":
    main()
