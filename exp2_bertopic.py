import json
import pandas as pd
import numpy as np
from scipy.stats import entropy
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

def chunk_text(text, chunk_size=400):
    """Splits text into context windows to capture deep body-paragraph semantics."""
    tokens = text.split()
    return [" ".join(tokens[i:i + chunk_size]) for i in range(0, len(tokens), chunk_size)]

def main():
    print("Loading and chunking corpus...")
    docs, decades, years, titles = [], [], [], []
    
    # Read all lines first so tqdm knows the total count for the progress bar
    with open("cleaned_corpus.jsonl", "r", encoding="utf-8") as f:
        lines = f.readlines()
        
    for line in tqdm(lines, desc="Chunking documents"):
        obj = json.loads(line)
        
        # ---------------------------------------------------------
        # RIGOR & EFFICIENCY BOUND:
        # We strictly use the first 3000 characters for consistent training.
        # This prevents the exponential memory explosion in UMAP/HDBSCAN
        # while bypassing the OCR boilerplate on title pages.
        # ---------------------------------------------------------
        text_to_process = obj["clean_text"][:3000]
        chunks = chunk_text(text_to_process)
        
        for chunk in chunks:
            if len(chunk.split()) > 50:  # Ignore tiny, leftover chunks
                docs.append(chunk)
                decades.append(obj["decade"])
                years.append(int(obj["year"]))
                titles.append(obj["title"])
            
    df = pd.DataFrame({"doc": docs, "decade": decades, "year": years, "title": titles})
    print(f"\nTotal efficient chunks generated for training: {len(df)}")
    
    # ---------------------------------------------------------
    # 1. Multi-GPU Document Embedding
    # ---------------------------------------------------------
    print("\nInitializing Multi-GPU Embedding Pool...")
    embedding_model = SentenceTransformer("all-mpnet-base-v2")
    pool = embedding_model.start_multi_process_pool()
    
    print("Encoding chunks across multiple GPUs (progress tracked by SentenceTransformers)...")
    # Using the updated `encode` method to avoid deprecation warnings
    embeddings = embedding_model.encode(df['doc'].tolist(), pool=pool)
    embedding_model.stop_multi_process_pool(pool)
    
    # ---------------------------------------------------------
    # 2. BERTopic Clustering
    # ---------------------------------------------------------
    print("\nClustering with BERTopic...")
    # verbose=True enables the built-in progress bars for UMAP and HDBSCAN
    topic_model = BERTopic(verbose=True, calculate_probabilities=False, nr_topics='auto')
    topics, _ = topic_model.fit_transform(df['doc'].tolist(), embeddings=embeddings)
    df['bertopic_cluster'] = topics
    
    print("Saving base chunk assignments...")
    df.to_csv("exp2_bertopic_chunked_assignments.csv", index=False)
    
    # ---------------------------------------------------------
    # 3. Output A: Topic Specialization (Shannon Entropy)
    # Defends against the "Document Volume Bias"
    # ---------------------------------------------------------
    print("\nCalculating Topic Diversity (Shannon Entropy) per decade...")
    clean_df = df[df['bertopic_cluster'] != -1] # Exclude the outlier/noise bin
    
    entropy_results = []
    
    for decade, group in tqdm(clean_df.groupby('decade'), desc="Calculating Entropy"):
        topic_counts = group['bertopic_cluster'].value_counts()
        proportions = topic_counts / topic_counts.sum()
        h = entropy(proportions)
        entropy_results.append({'Decade': int(str(decade)[:4]), 'Shannon_Entropy': h})
        
    entropy_df = pd.DataFrame(entropy_results).sort_values('Decade')
    entropy_df.to_csv("exp2_bertopic_entropy_per_decade.csv", index=False)
    
    # ---------------------------------------------------------
    # 4. Output B: Relative Topic Trajectories & Keywords
    # Calculates normalized prevalence and extracts raw words for plotting
    # ---------------------------------------------------------
    print("\nCalculating normalized topic prevalence & extracting keywords...")
    decade_totals = clean_df.groupby('decade').size()
    
    # Get absolute counts (Frequency)
    topic_decade_counts = clean_df.groupby(['decade', 'bertopic_cluster']).size().reset_index(name='Frequency')
    
    # Initialize Pandas progress apply
    tqdm.pandas(desc="Normalizing Trajectories")
    
    # Calculate Relative Prevalence
    topic_decade_counts['relative_prevalence'] = topic_decade_counts.progress_apply(
        lambda row: row['Frequency'] / decade_totals[row['decade']], axis=1
    )
    
    # Format 'Decade' as an integer 'Timestamp' for the plotting script
    topic_decade_counts['Timestamp'] = topic_decade_counts['decade'].apply(lambda d: int(str(d)[:4]))
    topic_decade_counts = topic_decade_counts.rename(columns={'bertopic_cluster': 'Topic'})
    
    # Extract the descriptive words directly from the BERTopic model
    print("Fetching cluster keywords...")
    topic_info = topic_model.get_topic_info()
    topic_info['Words'] = topic_info['Representation'].apply(lambda x: ", ".join(x))
    
    # Merge the descriptive words back into our trajectory dataframe
    final_trajectories = pd.merge(topic_decade_counts, topic_info[['Topic', 'Words']], on='Topic', how='left')
    
    # Reorder columns to exactly match the expectations of the visualization script
    final_trajectories = final_trajectories[['Topic', 'Words', 'Frequency', 'relative_prevalence', 'Timestamp']]
    
    final_trajectories.to_csv("exp2_bertopic_topics_over_time.csv", index=False)
    
    # ---------------------------------------------------------
    # 5. Output C: Broad Metadata Term Extraction
    # ---------------------------------------------------------
    print("\nExtracting broad title metadata for divergence mapping...")
    broad_terms = ['philosophy', 'general', 'dictionary', 'nature', 'science', 'elements', 'system']
    
    # We use the original non-chunked lengths for title counts to avoid duplicating title scores
    unique_titles_df = df.drop_duplicates(subset=['doc']) 
    unique_titles_df['broad_term_count'] = unique_titles_df['title'].apply(
        lambda t: sum(1 for word in broad_terms if word in str(t).lower())
    )
    unique_titles_df.groupby('decade')['broad_term_count'].sum().reset_index().to_csv("exp2_broad_terms_per_decade.csv", index=False)
    
    # (Optional) Save the model if you need hierarchical dendrograms later
    topic_model.save("historical_science_model")

    print("\nTopic Modeling Pipeline successfully finished! All CSVs saved.")

if __name__ == "__main__":
    main()