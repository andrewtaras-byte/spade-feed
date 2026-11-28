#!/usr/bin/env python3
"""SPADE hourly feed generator.

Runs once an hour (GitHub Actions). It:
  1. downloads recent headlines from RSS feeds,
  2. downloads daily closing prices,
  3. asks an AI model to write formal, source-linked entries,
  4. rejects any entry that cites unknown sources or contains unsupported numbers,
  5. writes feed.json, which the SPADE app downloads.
"""
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import quote
from zoneinfo import ZoneInfo

import feedparser
import requests

ET = ZoneInfo("America/New_York")
FEED_PATH = "feed.json"
STATE_PATH = "state.json"
RETENTION_DAYS = 30
USER_AGENT = "SPADE-feed/1.0"

API_KEY = os.environ.get("LLM_API_KEY", "")
API_URL = os.environ.get("LLM_API_URL") or "https://api.openai.com/v1/chat/completions"
MODEL = os.environ.get("LLM_MODEL", "")


def gnews(query):
    return ("https://news.google.com/rss/search?q=" + quote(query) +
            "&hl=en-US&gl=US&ceid=US:en")


# VERIFY every URL below and check each publisher's terms before launch.
TOPICS = {
    "hourly": [
        ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_all.xml"),
        ("Bureau of Labor Statistics", "https://www.bls.gov/feed/bls_latest.rss"),
        ("Google News", gnews("US economy OR stock market OR Federal Reserve when:3h")),
    ],
    "ai": [
        ("Google News", gnews("artificial intelligence companies adoption earnings when:2d")),
        ("Google News", gnews("AI spending data centers stocks when:2d")),
    ],
    "jpm": [("Google News", gnews("JPMorgan Chase when:2d"))],
    "msft": [("Google News", gnews("Microsoft Azure OR Copilot OR earnings when:2d"))],
}

# Daily-close CSV source (Stooq lists ^ndq as the Nasdaq Composite).
SYMBOLS = {"nasdaq": "^ndq", "jpm": "jpm.us", "msft": "msft.us"}

SPECS = {
    "hourly": {"words": "90 to 130",
               "focus": "what is currently moving the U.S. economy and financial markets"},
    "ai": {"words": "140 to 190",
           "focus": ("recent developments in artificial intelligence, how large companies are "
                     "adopting and using it, and how it is affecting markets")},
    "jpm": {"words": "100 to 140", "focus": "JPMorgan Chase"},
    "msft": {"words": "100 to 140", "focus": "Microsoft"},
}

SYSTEM_PROMPT = (
    "You are the writer for SPADE, a formal financial and technology publication. "
    "Write in a formal, neutral, precise tone, in plain language. Use ONLY the source items "
    "provided. Never add facts, figures, names or dates that are not in them. Do not give "
    "investment advice, predictions or opinions. Stay politically neutral. "
    "Return a single JSON object and nothing else."
)


def log(message):
    print(message, flush=True)


def now_utc():
    return datetime.now(timezone.utc)


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(text):
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_json(path, data):
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    os.replace(temp, path)


def empty_feed():
    return {
        "generatedAt": iso(now_utc()),
        "nasdaq": {"values": [], "caption": ""},
        "jpm": {"values": [], "caption": ""},
        "msft": {"values": [], "caption": ""},
        "entries": [],
    }


def strip_html(text):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


def fetch_items(feeds, max_age_hours, limit):
    cutoff = now_utc() - timedelta(hours=max_age_hours)
    found = {}
    for source_name, url in feeds:
        try:
            parsed = feedparser.parse(url, agent=USER_AGENT)
        except Exception as error:
            log("feed error: %s (%s)" % (url, error))
            continue
              log("feed %s: http=%s entries=%d" % (url[:70], parsed.get("status"), len(parsed.entries))) 
      for item in parsed.entries[:40]:
            link = item.get("link")
            title = strip_html(item.get("title", ""))
            if not link or not title:
                continue
            stamp = item.get("published_parsed") or item.get("updated_parsed")
            if stamp:
                published = datetime.fromtimestamp(time.mktime(stamp), tz=timezone.utc)
                if published < cutoff:
                    continue
            else:
                published = now_utc()
            found[link] = {
                "title": title,
                "url": link,
                "source": source_name,
                "published": iso(published),
                "summary": strip_html(item.get("summary", ""))[:500],
            }
    items = sorted(found.values(), key=lambda i: i["published"], reverse=True)
    return items[:limit]


def fetch_closes(symbol, days=30):
    ticker = {"^ndq": "^IXIC", "jpm.us": "JPM", "msft.us": "MSFT"}[symbol]
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/" + quote(ticker) +
           "?range=3mo&interval=1d")
    try:
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        response.raise_for_status()
        raw = response.json()["chart"]["result"][0]["indicators"]["quote"][0]["close"]
        closes = [float(c) for c in raw if c is not None]
        return closes[-days:] if len(closes) >= 5 else None
    except Exception as error:
        log("price error for %s: %s" % (symbol, error))
        return None


def llm_json(user_prompt):
    if not API_KEY or not MODEL:
        raise RuntimeError("LLM_API_KEY and LLM_MODEL must be set")
    payload = {
        "model": MODEL,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {"Authorization": "Bearer " + API_KEY, "Content-Type": "application/json"}
    last_error = None
    for attempt in range(3):
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=90)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            return json.loads(content)
        except Exception as error:
            last_error = error
            time.sleep(2 * (attempt + 1))
    log("model error: %s" % last_error)
    return None


NUMBER_PATTERN = re.compile(r"\d[\d,]*\.?\d*")


def numbers_supported(text, allowed_text):
    """Every number in the AI's text must appear in the source material."""
    allowed = allowed_text.replace(",", "")
    this_year = str(now_utc().year)
    for match in NUMBER_PATTERN.findall(text):
        number = match.replace(",", "").rstrip(".")
        if number in (this_year, "") or (number.isdigit() and int(number) < 10):
            continue
        if number not in allowed:
            log("rejected unsupported number: " + number)
            return False
    return True


def words(text):
    return len(text.split())


def write_entry(section, items, stamp):
    spec = SPECS[section]
    listing = []
    for number, item in enumerate(items, start=1):
        listing.append("%d. [%s] %s (published %s)\nURL: %s\nSummary: %s" % (
            number, item["source"], item["title"], item["published"], item["url"], item["summary"]))
    prompt = (
        "Write one SPADE entry about " + spec["focus"] + ".\n"
        "Rules:\n"
        "- Body: one paragraph of " + spec["words"] + " words. Explain what happened and why it "
        "matters to markets or businesses.\n"
        "- Label: a short category name of at most 4 words that says what the item is.\n"
        "- Title: a formal headline.\n"
        "- Uncertainty: one sentence on what is not yet known.\n"
        "- source_urls: the URLs you used, copied exactly from the list.\n"
        "- If the items contain nothing materially new or reliable, return {\"skip\": true}.\n"
        "Return JSON: {\"skip\": false, \"label\": \"\", \"title\": \"\", \"body\": \"\", "
        "\"uncertainty\": \"\", \"source_urls\": []}\n\nSOURCE ITEMS:\n" + "\n\n".join(listing)
    )
    result = llm_json(prompt)
    if not result or result.get("skip"):
        return None
    label = str(result.get("label", "")).strip()
    title = str(result.get("title", "")).strip()
    body = str(result.get("body", "")).strip()
    uncertainty = str(result.get("uncertainty", "")).strip()
    urls = result.get("source_urls") or []
    by_url = {item["url"]: item for item in items}
    used = [by_url[u] for u in urls if u in by_url]
    if not label or words(label) > 4 or not title or words(body) < 40 or not used:
        log("rejected entry: failed structure checks")
        return None
    source_text = " ".join(i["title"] + " " + i["summary"] for i in used)
    if not numbers_supported(body + " " + title, source_text):
        return None
    entry_id = hashlib.sha1((section + iso(stamp)).encode()).hexdigest()[:12]
    return {
        "id": entry_id,
        "publishedAt": iso(stamp),
        "section": section,
        "label": label,
        "title": title,
        "body": body,
        "uncertainty": uncertainty,
        "sources": [{"name": i["source"] + ": " + i["title"][:60], "url": i["url"]} for i in used],
    }


def write_caption(values, items):
    if len(values) < 2 or not items:
        return None
    change = (values[-1] - values[-2]) / values[-2] * 100
    facts = "The Nasdaq Composite's latest daily change is %+.2f%%." % change
    headlines = "\n".join("- " + i["title"] for i in items[:10])
    prompt = (
        "Write ONE formal sentence (at most 35 words) describing the main factor or factors "
        "moving the Nasdaq Composite right now. Use only these facts and headlines.\n"
        "FACT: " + facts + "\nHEADLINES:\n" + headlines + "\n"
        "Return JSON: {\"caption\": \"\"}"
    )
    result = llm_json(prompt)
    caption = str((result or {}).get("caption", "")).strip()
    if not caption or words(caption) > 45:
        return None
    if not numbers_supported(caption, facts + " " + headlines):
        return None
    return caption


def entry_day_et(entry):
    return parse_iso(entry["publishedAt"]).astimezone(ET).date()


def main():
    if not API_KEY or not MODEL:
        log("Missing LLM_API_KEY or LLM_MODEL. Nothing was changed.")
        return 1

    now = now_utc()
    stamp = now.replace(minute=0, second=0, microsecond=0)
    feed = load_json(FEED_PATH, empty_feed())
    state = load_json(STATE_PATH, {"seen": []})
    seen = set(state.get("seen", []))
    entries = feed.get("entries", [])
    existing_ids = {e["id"] for e in entries}

    for key in ("nasdaq", "jpm", "msft"):
        closes = fetch_closes(SYMBOLS[key])
        feed.setdefault(key, {"values": [], "caption": ""})
        if closes:
            feed[key]["values"] = closes

    hourly_items = [i for i in fetch_items(TOPICS["hourly"], 3, 25) if i["url"] not in seen]
    if hourly_items:
        entry = write_entry("hourly", hourly_items, stamp)
        if entry and entry["id"] not in existing_ids:
            entries.append(entry)
            existing_ids.add(entry["id"])
            seen.update(s["url"] for s in entry["sources"])
            log("added hourly entry: " + entry["title"])
        caption = write_caption(feed["nasdaq"]["values"], hourly_items)
        if caption:
            feed["nasdaq"]["caption"] = caption

    today = now.astimezone(ET).date()
    for section in ("ai", "jpm", "msft"):
        if any(e["section"] == section and entry_day_et(e) == today for e in entries):
            continue
        lookback = 24 if section != "ai" else 36
        items = [i for i in fetch_items(TOPICS[section], lookback, 25) if i["url"] not in seen]
        if not items:
            log("no new items for " + section)
            continue
        entry = write_entry(section, items, stamp)
        if entry and entry["id"] not in existing_ids:
            entries.append(entry)
            existing_ids.add(entry["id"])
            seen.update(s["url"] for s in entry["sources"])
            log("added %s entry: %s" % (section, entry["title"]))

    cutoff = now - timedelta(days=RETENTION_DAYS)
    entries = [e for e in entries if parse_iso(e["publishedAt"]) >= cutoff]
    entries.sort(key=lambda e: e["publishedAt"], reverse=True)
    feed["entries"] = entries
    feed["generatedAt"] = iso(now)
    save_json(FEED_PATH, feed)
    save_json(STATE_PATH, {"seen": list(seen)[-800:]})
    log("feed written with %d entries" % len(entries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
