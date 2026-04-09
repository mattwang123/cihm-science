import json
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from bertopic import BERTopic

def main():
    print("Loading cleaned corpus...")
    docs = []
    decades = []
    years = []
    titles = []
    
    with open("cleaned_corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            # Some extremely long docs might crash BERT embeddings, let's truncate to first 5000 chars for BERTopic
            # Or first 1000 words. We'll stick to a reasonable length.
            text = obj["clean_text"]
            # Just take the first 5000 characters to ensure transformer memory is fine.
            docs.append(text[:5000])
            decades.append(obj["decade"])
            years.append(obj["year"])
            titles.append(obj["title"])
            
    df = pd.DataFrame({
        "doc": docs,
        "decade": decades,
        "year": years,
        "title": titles
    })
    
    # 1. LDA for Macro Topics (15 topics)
    print("Running LDA (15 topics)...")
    tf_vectorizer = CountVectorizer(max_df=0.95, min_df=2, max_features=5000, stop_words='english')
    tf = tf_vectorizer.fit_transform(docs)
    
    lda = LatentDirichletAllocation(n_components=15, random_state=42, n_jobs=-1)
    lda_topics = lda.fit_transform(tf)
    
    df['lda_topic'] = lda_topics.argmax(axis=1)
    
    # Save LDA proportions per decade for streamgraph
    lda_crosstab = pd.crosstab(df['decade'], df['lda_topic'], normalize='index')
    lda_crosstab.to_csv("lda_proportions_by_decade.csv")
    
    # 2. BERTopic for micro-clusters
    print("Running BERTopic...")
    # Reduce dimensionality more effectively to prevent memory issues
    topic_model = BERTopic(language="english", calculate_probabilities=False, verbose=True)
    topics, _ = topic_model.fit_transform(docs)
    df['bertopic_cluster'] = topics
    
    # Track unique BERTopic clusters per decade (excluding outlier -1)
    clean_df = df[df['bertopic_cluster'] != -1]
    unique_clusters = clean_df.groupby('decade')['bertopic_cluster'].nunique().reset_index()
    unique_clusters.rename(columns={'bertopic_cluster': 'unique_clusters_count'}, inplace=True)
    
    unique_clusters.to_csv("bertopic_clusters_per_decade.csv", index=False)
    
    # Save title frequencies for broad terms
    # "Philosophy", "General", "Dictionary", "Nature", "Science"
    broad_terms = ['philosophy', 'general', 'dictionary', 'nature', 'science', 'elements', 'system']
    
    def count_broad_terms(title):
        t = title.lower()
        return sum(1 for word in broad_terms if word in t)
        
    df['broad_term_count'] = df['title'].apply(count_broad_terms)
    
    # sum of occurrences or mean? We'll track total broad term occurrences per decade
    broad_term_decades = df.groupby('decade')['broad_term_count'].sum().reset_index()
    broad_term_decades.to_csv("broad_terms_per_decade.csv", index=False)
    
    print("Topic Modeling finished and saved.")

if __name__ == "__main__":
    main()
