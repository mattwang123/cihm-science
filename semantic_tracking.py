import json
import pandas as pd
from gensim.models import FastText
import re

def slice_decade_to_period(decade_str):
    # Map decades to 50-yr periods: "1650s" to "1690s" -> "1650-1700", etc.
    year = int(decade_str[:3] + "0")
    if 1650 <= year < 1700: return "1650-1700"
    if 1700 <= year < 1750: return "1700-1750"
    if 1750 <= year < 1800: return "1750-1800"
    if 1800 <= year <= 1850: return "1800-1850"
    return "Other"

def main():
    print("Loading cleaned corpus for FastText...")
    periods = {"1650-1700": [], "1700-1750": [], "1750-1800": [], "1800-1850": []}
    
    with open("cleaned_corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            period = slice_decade_to_period(obj["decade"])
            if period in periods:
                tokens = obj["clean_text"].split() # Already lowered and punctuated
                periods[period].append(tokens)
                
    query_words = ["philosophy", "science", "experiment", "nature"]
    results = []

    for period, docs in periods.items():
        print(f"Training FastText for period {period} on {len(docs)} documents...")
        if len(docs) == 0:
            continue
            
        # Character n-grams handle OCR errors
        model = FastText(sentences=docs, vector_size=100, window=5, min_count=5, workers=4, epochs=5)
        
        for q in query_words:
            if q in model.wv.key_to_index:
                neighbors = model.wv.most_similar(q, topn=5)
                # neighbors is [(word, score), ...]
                n_str = ", ".join([f"{w} ({s:.2f})" for w, s in neighbors])
                results.append({"Period": period, "Query": q, "Top 5 Neighbors": n_str})
            else:
                results.append({"Period": period, "Query": q, "Top 5 Neighbors": "N/A"})
                
    results_df = pd.DataFrame(results)
    results_df.to_csv("semantic_drift.csv", index=False)
    print("Semantic tracking complete. Output saved to semantic_drift.csv")

if __name__ == "__main__":
    main()
