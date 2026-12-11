"""Download Wikipedia articles as plain text into data/.  Run: python fetch_wikipedia.py
Edit TOPICS to any single theme you like (8 articles is a good size)."""
import requests
from src import config

TOPICS = [
    "Solar energy", "Wind power", "Hydroelectricity", "Geothermal energy",
    "Nuclear power", "Renewable energy", "Energy storage", "Photovoltaic system",
]

config.DATA_DIR.mkdir(exist_ok=True)
for title in TOPICS:
    r = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "prop": "extracts", "explaintext": 1,
                "titles": title, "format": "json", "redirects": 1},
        headers={"User-Agent": "rag-doc-qa-student-project/1.0"},
        timeout=30,
    )
    page = next(iter(r.json()["query"]["pages"].values()))
    text = page.get("extract", "")
    (config.DATA_DIR / f'{title.replace(" ", "_")}.txt').write_text(text, encoding="utf-8")
    print(f"Saved {title}: {len(text)} chars")
