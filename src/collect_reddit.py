"""Polite, rate-limited collector for public Telugu-English Reddit posts/comments."""

import csv
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Set

USER_AGENT = "TeluguEnglishSentimentAnalyzer/0.1 (educational NLP project)"
SUBREDDITS = ("Ni_Bondha", "telugu", "tollywood", "hyderabad")
OUTPUT_PATH = Path("data/raw/comments.csv")


def fetch_json(url: str) -> Dict:
    """Fetch JSON from a public Reddit URL with a polite User-Agent."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def collect_from_subreddit(
    subreddit: str,
    seen_ids: Set[str],
    target_rows: int,
    rows: List[Dict[str, str]],
    delay: float = 1.5,
) -> None:
    """Collect public post titles/selftext and top-level comments from a subreddit."""
    after: str | None = None
    pages = 0
    max_pages = 5

    while len(rows) < target_rows and pages < max_pages:
        url = f"https://www.reddit.com/r/{subreddit}/hot.json?limit=50"
        if after:
            url += f"&after={after}"

        try:
            data = fetch_json(url)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            print(f"Skipping {url}: {exc}")
            break

        children = data.get("data", {}).get("children", [])
        if not children:
            break

        for child in children:
            post = child.get("data", {})
            post_id = post.get("id", "")
            if not post_id or post_id in seen_ids:
                continue

            title = (post.get("title") or "").strip()
            selftext = (post.get("selftext") or "").strip()
            combined = f"{title} {selftext}".strip() if selftext else title

            if combined and combined not in ("[deleted]", "[removed]") and len(combined) >= 15:
                seen_ids.add(post_id)
                rows.append(
                    {
                        "id": f"reddit_post_{post_id}",
                        "text": combined.replace("\n", " ").strip(),
                        "source": f"reddit:r/{subreddit}",
                    }
                )
                if len(rows) >= target_rows:
                    return

            # Also fetch comments for this post if we still need more rows
            permalink = post.get("permalink")
            if permalink and len(rows) < target_rows:
                time.sleep(delay)
                try:
                    c_data = fetch_json(f"https://www.reddit.com{permalink}.json?limit=50")
                    if isinstance(c_data, list) and len(c_data) > 1:
                        for c_child in c_data[1].get("data", {}).get("children", []):
                            c_body = (c_child.get("data", {}).get("body") or "").strip()
                            c_id = c_child.get("data", {}).get("id", "")
                            author = c_child.get("data", {}).get("author", "")
                            if (
                                c_id
                                and c_id not in seen_ids
                                and author != "AutoModerator"
                                and c_body not in ("[deleted]", "[removed]", "")
                                and len(c_body) >= 15
                            ):
                                seen_ids.add(c_id)
                                rows.append(
                                    {
                                        "id": f"reddit_comment_{c_id}",
                                        "text": c_body.replace("\n", " ").strip(),
                                        "source": f"reddit:r/{subreddit}",
                                    }
                                )
                                if len(rows) >= target_rows:
                                    return
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                    pass

        after = data.get("data", {}).get("after")
        if not after:
            break
        pages += 1
        time.sleep(delay)


def main(target_rows: int = 600) -> None:
    """Collect public Reddit posts and comments and save to data/raw/comments.csv."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, str]] = []
    seen_ids: Set[str] = set()

    for sub in SUBREDDITS:
        if len(rows) >= target_rows:
            break
        print(f"Collecting from r/{sub} (current: {len(rows)}/{target_rows})...")
        collect_from_subreddit(sub, seen_ids, target_rows, rows)

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "text", "source"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
