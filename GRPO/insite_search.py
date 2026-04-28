import requests
import time
from urllib.parse import quote
from bs4 import BeautifulSoup
from xml.etree import ElementTree as ET


class UnifiedSearchAPI:
    def __init__(self, max_results: int = 10, timeout: int = 10):
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
        )
        self.max_results = max_results
        self.timeout = timeout

    def search_wikipedia(self, query: str) -> dict:
        url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": self.max_results,
            "format": "json",
        }

        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()

            results = []
            for idx, item in enumerate(
                data.get("query", {}).get("search", [])[: self.max_results], 1
            ):
                results.append(
                    {
                        "title": item.get("title", ""),
                        "url": f"https://en.wikipedia.org/wiki/{quote(item['title'].replace(' ', '_'))}",
                        "rank": idx,
                    }
                )

            return self._success_response("Wikipedia", query, results)
        except Exception as e:
            return self._error_response("Wikipedia", query, str(e))

    def search_amazon(self, query: str) -> dict:
        url = "https://www.amazon.com/s"
        params = {"k": query}
        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
        }

        try:
            response = self.session.get(
                url, params=params, headers=headers, timeout=self.timeout
            )
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")

            results = []
            items = soup.select('[data-component-type="s-search-result"]')

            for item in items:
                if len(results) >= self.max_results:
                    break

                title_elem = item.select_one("h2 span") or item.select_one("h2 a span")
                link_elem = item.select_one("a.a-link-normal") or item.select_one(
                    "h2 a"
                )

                if title_elem and link_elem:
                    title = title_elem.get_text(strip=True)
                    link = link_elem.get("href", "")

                    if title and link:
                        if not link.startswith("http"):
                            link = "https://www.amazon.com" + link

                        results.append(
                            {"title": title, "url": link, "rank": len(results) + 1}
                        )

            return self._success_response("Amazon", query, results)
        except Exception as e:
            return self._error_response("Amazon", query, str(e))

    def search_reddit(self, query: str) -> dict:
        url = "https://www.reddit.com/search.json"
        params = {"q": query, "limit": self.max_results}

        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()

            results = []
            for idx, item in enumerate(
                data.get("data", {}).get("children", [])[: self.max_results], 1
            ):
                post = item.get("data", {})
                title = post.get("title", "")
                permalink = post.get("permalink", "")

                if title and permalink:
                    results.append(
                        {
                            "title": title,
                            "url": f"https://www.reddit.com{permalink}",
                            "rank": idx,
                        }
                    )

            return self._success_response("Reddit", query, results)
        except Exception as e:
            return self._error_response("Reddit", query, str(e))

    def search_stackoverflow(self, query: str) -> dict:
        url = "https://api.stackexchange.com/2.3/search/advanced"
        params = {
            "order": "desc",
            "sort": "relevance",
            "q": query,
            "site": "stackoverflow",
            "pagesize": self.max_results,
        }

        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()

            results = []
            for idx, item in enumerate(data.get("items", [])[: self.max_results], 1):
                title = item.get("title", "")
                link = item.get("link", "")

                if title and link:
                    results.append({"title": title, "url": link, "rank": idx})

            return self._success_response("Stack Overflow", query, results)
        except Exception as e:
            return self._error_response("Stack Overflow", query, str(e))

    def search_bbc(self, query: str) -> dict:
        url = "https://bbc-news-api.vercel.app/latest"
        params = {"lang": "english"}

        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()

            results = []

            if data.get("status") == 200 and "Latest" in data:
                articles = data["Latest"]

                for article in articles:
                    if len(results) >= self.max_results:
                        break

                    title = article.get("title", "")
                    news_link = article.get("news_link", "")

                    if not title or not news_link:
                        continue

                    if query and query.lower() not in title.lower():
                        continue

                    results.append(
                        {"title": title, "url": news_link, "rank": len(results) + 1}
                    )

                if query and not results:
                    for article in articles[: self.max_results]:
                        title = article.get("title", "")
                        news_link = article.get("news_link", "")

                        if title and news_link:
                            results.append(
                                {
                                    "title": title,
                                    "url": news_link,
                                    "rank": len(results) + 1,
                                }
                            )

            return self._success_response("BBC News", query, results)
        except Exception as e:
            return self._error_response("BBC News", query, str(e))

    def search_arxiv(self, query: str) -> dict:
        url = "http://export.arxiv.org/api/query"
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": self.max_results,
        }

        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()

            root = ET.fromstring(response.content)
            ATOM_NS = "{http://www.w3.org/2005/Atom}"

            results = []
            entries = root.findall(f"{ATOM_NS}entry")[: self.max_results]

            for idx, entry in enumerate(entries, 1):
                title_elem = entry.find(f"{ATOM_NS}title")
                id_elem = entry.find(f"{ATOM_NS}id")

                if title_elem is not None and id_elem is not None:
                    title_text = title_elem.text
                    id_text = id_elem.text

                    if title_text and id_text:
                        title = " ".join(title_text.split())
                        url = id_text.strip()

                        results.append({"title": title, "url": url, "rank": idx})

            return self._success_response("arXiv", query, results)
        except Exception as e:
            return self._error_response("arXiv", query, str(e))

    def search_nature(self, query: str) -> dict:
        url = "https://www.nature.com/search"
        params = {"q": query, "order": "relevance"}

        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

        try:
            response = self.session.get(
                url, params=params, headers=headers, timeout=self.timeout
            )
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")

            results = []
            articles = soup.select("article.c-card")

            for article in articles:
                if len(results) >= self.max_results:
                    break

                title_elem = article.find("h3", class_="c-card__title") or article.find(
                    "h2"
                )
                if not title_elem:
                    continue

                link_elem = title_elem.find("a")
                if not link_elem:
                    continue

                title = link_elem.get_text(strip=True)
                article_url = link_elem.get("href", "")

                if not title or not article_url:
                    continue

                if article_url.startswith("/"):
                    article_url = "https://www.nature.com" + article_url

                date_elem = article.find("time")
                if date_elem:
                    date = date_elem.get_text(strip=True)
                    title = f"{title} ({date})"

                results.append(
                    {"title": title, "url": article_url, "rank": len(results) + 1}
                )

            return self._success_response("Nature", query, results)
        except Exception as e:
            return self._error_response("Nature", query, str(e))

    def search_imdb(self, query: str) -> dict:
        first_char = query[0].lower() if query else "a"
        url = (
            f"https://v3.sg.media-imdb.com/suggestion/{first_char}/{quote(query)}.json"
        )

        try:
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()

            results = []
            valid_types = [
                "feature",
                "TV series",
                "TV movie",
                "TV mini series",
                "video",
                "short",
                "TV short",
                "TV special",
            ]

            for item in data.get("d", []):
                if len(results) >= self.max_results:
                    break

                item_type = item.get("q", "")
                if item_type not in valid_types:
                    continue

                title = item.get("l", "")
                imdb_id = item.get("id", "")

                if title and imdb_id:
                    year = item.get("y", "")
                    display_title = f"{title} ({year})" if year else title

                    results.append(
                        {
                            "title": display_title,
                            "url": f"https://www.imdb.com/title/{imdb_id}/",
                            "rank": len(results) + 1,
                        }
                    )

            return self._success_response("IMDb", query, results)
        except Exception as e:
            return self._error_response("IMDb", query, str(e))

    def search_goodreads(self, query: str) -> dict:
        url = "https://www.goodreads.com/search"
        params = {"q": query}

        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")

            results = []
            for item in soup.select(".bookTitle"):
                if len(results) >= self.max_results:
                    break

                title = item.get_text(strip=True)
                book_url = item.get("href", "")

                if title and book_url:
                    if not book_url.startswith("http"):
                        book_url = "https://www.goodreads.com" + book_url

                    results.append(
                        {"title": title, "url": book_url, "rank": len(results) + 1}
                    )

            return self._success_response("Goodreads", query, results)
        except Exception as e:
            return self._error_response("Goodreads", query, str(e))

    def search_github(self, query: str) -> dict:
        url = "https://api.github.com/search/repositories"
        params = {"q": query, "per_page": self.max_results, "sort": "stars"}

        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()

            results = []
            for idx, item in enumerate(data.get("items", [])[: self.max_results], 1):
                full_name = item.get("full_name", "")
                html_url = item.get("html_url", "")

                if full_name and html_url:
                    results.append({"title": full_name, "url": html_url, "rank": idx})

            return self._success_response("GitHub", query, results)
        except Exception as e:
            return self._error_response("GitHub", query, str(e))

    def search(self, platform: str, query: str, max_retries: int = 5) -> list:
        mapping = {
            "Wikipedia": "wikipedia",
            "Reddit": "reddit",
            "Stack Overflow": "stackoverflow",
            "GitHub": "github",
            "arXiv": "arxiv",
            "Amazon": "amazon",
            "IMDb": "imdb",
            "Goodreads": "goodreads",
            "BBC News": "bbc",
            "Nature": "nature",
        }
        platform = mapping[platform]

        supported_platforms = [
            "wikipedia",
            "reddit",
            "stackoverflow",
            "github",
            "arxiv",
            "amazon",
            "imdb",
            "goodreads",
            "bbc",
            "nature",
        ]
        if platform not in supported_platforms:
            return []

        method_name = f"search_{platform}"
        func = getattr(self, method_name)

        for attempt in range(max_retries):
            try:
                result = func(query)
                if result.get("success"):
                    return result["results"]
            except Exception as e:
                result = []
            time.sleep(1 * (attempt + 1))

        return result

    def _success_response(self, source: str, query: str, results: list[dict]) -> dict:
        return {
            "success": True,
            "source": source,
            "query": query,
            "total_results": len(results),
            "results": results[: self.max_results],
        }

    def _error_response(self, source: str, query: str, error: str) -> dict:
        return {
            "success": False,
            "source": source,
            "query": query,
            "error": error,
            "total_results": 0,
            "results": [],
        }
