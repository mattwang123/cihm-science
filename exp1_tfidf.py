import json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import text

def slice_decade_to_period(decade_str):
    year = int(str(decade_str)[:3] + "0")
    if 1650 <= year < 1800: return "Pre-1800 (Unified Era)"
    if 1800 <= year <= 1850: return "1800-1850 (Specialized Era)"
    return "Other"

def extract_context_windows(tokens, query, window_size=15):
    windows = []
    for i, token in enumerate(tokens):
        if token == query:
            start = max(0, i - window_size)
            end = min(len(tokens), i + window_size + 1)
            windows.append(" ".join(tokens[start:end]))
    return windows

def main():
    print("Loading corpus for TF-IDF Context Tracking...")
    corpus_data = {"Pre-1800 (Unified Era)": [], "1800-1850 (Specialized Era)": []}
    
    with open("cleaned_corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            period = slice_decade_to_period(obj["decade"])
            if period in corpus_data:
                text_slice = " ".join(obj["clean_text"].split()[:500])
                corpus_data[period].append(text_slice.split())
                
    query_words = ["philosophy", "science", "experiment", "system"]
    results = []
    
    # ---------------------------------------------------------
    # THE RIGOROUS FIX: Scrubbing the Boilerplate
    # ---------------------------------------------------------
    historical_boilerplate = [
        # Institutional & Publishing Metadata
        'journal', 'page', 'line', 'vol', 'read', 'society', 'royal', 
        'university', 'library', 'american', 'edinburgh', 'arts', 
        'illustrated', 'account', 'dictionary', 'volume', 'published',
        'chapter', 'fig', 'plate', 'subject', 'new', 'great',
        # Names and Titles
        'silliman', 'esq', 'frs', 'mr', 'dr', 'prof', 'sir',
        # OCR Artifacts
        'fuch', 'thefe', 'fame', 'fome', 'fo'
    ]
    
    # Combine standard English stopwords, our queries, and the boilerplate
    custom_stop_words = list(text.ENGLISH_STOP_WORDS) + query_words + historical_boilerplate

    for period, docs in corpus_data.items():
        print(f"\nAnalyzing {period}...")
        
        for query in query_words:
            context_docs = []
            for doc_tokens in docs:
                context_docs.extend(extract_context_windows(doc_tokens, query))
                
            if not context_docs:
                results.append({"Period": period, "Query": query, "Top 5 TF-IDF Context Words": "N/A"})
                continue
                
            # Run TF-IDF strictly on the context windows
            vectorizer = TfidfVectorizer(stop_words=custom_stop_words, max_features=1000)
            tfidf_matrix = vectorizer.fit_transform(context_docs)
            
            # Sum the TF-IDF scores for each word across all context windows
            summed_tfidf = np.asarray(tfidf_matrix.sum(axis=0)).flatten()
            vocab = vectorizer.get_feature_names_out()
            
            # Get top 5 scoring words
            top_indices = summed_tfidf.argsort()[-5:][::-1]
            top_words = [f"{vocab[i]} ({summed_tfidf[i]:.2f})" for i in top_indices]
            
            results.append({
                "Period": period, 
                "Query": query, 
                "Top 5 TF-IDF Context Words": ", ".join(top_words)
            })
                
    results_df = pd.DataFrame(results)
    results_df.to_csv("semantic_drift_tfidf.csv", index=False)
    print("\nTF-IDF tracking complete. Output saved to semantic_drift_tfidf.csv")

if __name__ == "__main__":
    main()