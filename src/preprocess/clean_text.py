import json
import os
import re
import glob
import pandas as pd

def clean_headline(text: str) -> str:
    """
    Clean a single headline/description string.
    """
    if not text:
        return ""
    
    # Remove NewsAPI's truncation marker, e.g. "... [+1234 chars]"
    text = re.sub(r"\[\+\d+ chars\]", "", text)
    
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    
    # Remove " - SourceName" suffix often appended to titles
    text = re.sub(r"\s*-\s*[A-Za-z0-9\s]+$", "", text)
    
    # Remove HTML entities like &amp;
    text = re.sub(r"&[a-z]+;", "", text)
    
    # Collapse multiple spaces/newlines into one space
    text = re.sub(r"\s+", " ", text)
    
    return text.strip()


def is_relevant(headline: str, company: str) -> bool:
    """
    Keep only articles where the company name actually appears
    in the headline itself (case-insensitive) — a much stronger
    relevance signal than NewsAPI's search matching alone.
    """
    return company.lower() in (headline or "").lower()


def load_and_clean_company_news(company: str) -> pd.DataFrame:
    """
    Load all raw JSON files for a company and return a cleaned DataFrame.
    """
    pattern = f"data/raw/news/{company}_*.json"
    files = glob.glob(pattern)
    
    rows = []
    for filepath in files:
        with open(filepath, "r") as f:
            data = json.load(f)
        
        for article in data.get("articles", []):
            title = clean_headline(article.get("title"))
            description = clean_headline(article.get("description"))
            
            # Skip junk rows with no usable text
            if not title:
                continue
            
            # Skip articles where company name isn't actually in the headline
            if not is_relevant(title, company):
                continue
            
            rows.append({
                "date": article.get("publishedAt", "")[:10],  # keep just YYYY-MM-DD
                "company": company,
                "headline_clean": title,
                "description_clean": description,
                "source": article.get("source", {}).get("name", "unknown"),
            })
    
    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    #companies = ["Apple", "Tesla", "Microsoft"]
    from src.config import COMPANY_NAMES
    ...
    companies = COMPANY_NAMES
    
    os.makedirs("data/processed", exist_ok=True)
    
    all_dfs = []
    for company in companies:
        df = load_and_clean_company_news(company)
        print(f"{company}: {len(df)} cleaned articles")
        all_dfs.append(df)
    
    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv("data/processed/news_cleaned.csv", index=False)
    print(f"Saved {len(combined)} total rows -> data/processed/news_cleaned.csv")