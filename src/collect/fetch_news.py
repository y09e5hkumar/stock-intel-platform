import requests
import os
import json
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()  # reads .env and loads NEWS_API_KEY into environment

API_KEY = os.getenv("NEWS_API_KEY")
BASE_URL = "https://newsapi.org/v2/everything"

def fetch_news(company: str, page_size: int = 100):
    params = {
        "q": company,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": page_size,
        "domains": "reuters.com,bloomberg.com,cnbc.com,marketwatch.com,finance.yahoo.com,wsj.com,businessinsider.com,fortune.com,ft.com,barrons.com",
        "apiKey": API_KEY,
    }
    
    response = requests.get(BASE_URL, params=params)
    
    if response.status_code != 200:
        print(f"Error fetching news for {company}: {response.status_code} - {response.text}")
        return None
    
    data = response.json()
    
    # Save raw JSON
    os.makedirs("data/raw/news", exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    save_path = f"data/raw/news/{company}_{today}.json"
    
    with open(save_path, "w") as f:
        json.dump(data, f, indent=2)
    
    print(f"Saved {len(data.get('articles', []))} articles for {company} -> {save_path}")
    return data

if __name__ == "__main__":
    #companies = ["Apple", "Tesla", "Microsoft"]
    
    from src.config import COMPANY_NAMES
    ...
    companies = COMPANY_NAMES

    for c in companies:
        fetch_news(c)