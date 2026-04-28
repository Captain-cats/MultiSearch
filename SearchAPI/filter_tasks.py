import json
from urllib.parse import urlparse

cache = {}
with open("data/cache_urls.jsonl", "r", encoding="utf-8") as file:
    for line in file:
        entry = json.loads(line)
        cache[entry["url"]] = entry["content"]
print(f"Loaded {len(cache)} cached URLs.")

search_apis = {}
with open("data/search_api.json", "r", encoding="utf-8") as file:
    data = json.load(file)
    for item in data:
        search_apis[item["domain"]] = item["name"]

nothing = []
filtered = []
with open("data/generated_tasks_single.json", "r", encoding="utf-8") as file:
    data = json.load(file)
    for item in data:
        reference_urls = item.get("reference_urls", [])
        actual_urls = []
        for url in reference_urls:
            content = cache[url]
            if not content:
                # print(f"Missing content for URL: {url}")
                pass
            else:
                actual_urls.append(url)
        if not actual_urls:
            # print(f"{item["task"]}")
            nothing.append(item)
        else:
            item["reference_urls"] = actual_urls
            filtered.append(item)

print(f"Total tasks with no cached content: {len(nothing)}")
print(f"Total tasks with cached content: {len(filtered)}")

with open("generated_tasks_single.json", "w", encoding="utf-8") as file:
    json.dump(filtered, file, ensure_ascii=False, indent=4)

nothing = []
filtered = []
with open("data/generated_tasks_multi.json", "r", encoding="utf-8") as file:
    data = json.load(file)
    for item in data:
        reference_urls = item.get("reference_urls", [])
        actual_urls = []
        actual_apis = set()
        for url in reference_urls:
            content = cache[url]
            if not content:
                # print(f"Missing content for URL: {url}")
                pass
            else:
                actual_urls.append(url)
                domain = urlparse(url).netloc
                actual_apis.add(search_apis[domain])
        if not actual_urls:
            # print(f"{item["task"]}")
            nothing.append(item)
        elif len(actual_apis) == 1:
            # print(f"{item['task']}")
            nothing.append(item)
        else:
            item["reference_urls"] = actual_urls
            item["reference_apis"] = list(actual_apis)
            filtered.append(item)

print(f"Total tasks with no cached content and only one API: {len(nothing)}")
print(f"Total tasks with cached content: {len(filtered)}")

with open("generated_tasks_multi.json", "w", encoding="utf-8") as file:
    json.dump(filtered, file, ensure_ascii=False, indent=4)
