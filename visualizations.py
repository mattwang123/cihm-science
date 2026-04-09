import pandas as pd
import matplotlib.pyplot as plt

def plot_divergence():
    try:
        broad = pd.read_csv("broad_terms_per_decade.csv")
        clusters = pd.read_csv("bertopic_clusters_per_decade.csv")
    except:
        print("Missing data for divergence plot.")
        return

    # Merge on decade
    df = pd.merge(broad, clusters, on='decade', how='outer').fillna(0)
    
    if len(df) == 0: return
    
    # Sort by decade
    df['year'] = df['decade'].apply(lambda x: int(x[:4]))
    df = df.sort_values('year')

    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:blue'
    ax1.set_xlabel('Decade')
    ax1.set_ylabel('Broad Term Frequency in Titles', color=color)
    ax1.plot(df['decade'], df['broad_term_count'], color=color, marker='o', linewidth=2, label='Title Freq')
    ax1.tick_params(axis='y', labelcolor=color)
    plt.xticks(rotation=45)

    ax2 = ax1.twinx()  
    color = 'tab:red'
    ax2.set_ylabel('Cumulative Unique BERTopic Clusters', color=color)  
    
    df['cumulative_clusters'] = df['unique_clusters_count'].cumsum()
    ax2.plot(df['decade'], df['cumulative_clusters'], color=color, marker='s', linewidth=2, label='Cum. Clusters', linestyle='--')
    ax2.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()  
    plt.title("The Specialization Lag: Title Generalization vs. Content Fragmentation")
    
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')

    plt.savefig("lag_divergence_plot.png", dpi=300)
    plt.close()
    
def plot_streamgraph():
    try:
        lda = pd.read_csv("lda_proportions_by_decade.csv")
    except:
        print("Missing data for streamgraph.")
        return
        
    if len(lda) == 0: return
        
    lda_sorted = lda.sort_values('decade')
    decades = lda_sorted['decade'].values
    
    topics_cols = [col for col in lda.columns if col != 'decade']
    y = [lda_sorted[col].values for col in topics_cols]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.stackplot(decades, y, labels=[f"Topic {t}" for t in topics_cols], alpha=0.8)
    
    ax.set_title("Disciplinary Streamgraph (1650-1850)")
    ax.set_ylabel("Topic Proportion")
    ax.set_xlabel("Decade")
    plt.xticks(rotation=45)
    
    box = ax.get_position()
    ax.set_position([box.x0, box.y0, box.width * 0.85, box.height])
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    
    plt.savefig("disciplinary_streamgraph.png", dpi=300)
    plt.close()

def make_markdown_table():
    try:
        df = pd.read_csv("semantic_drift.csv")
    except:
        return
        
    md = "# Semantic Drift Tables\n\n"
    for query in df['Query'].unique():
        sub = df[df['Query'] == query]
        md += f"### Query: `{query}`\n"
        md += sub.to_markdown(index=False)
        md += "\n\n"
        
    with open("semantic_drift_tables.md", "w") as f:
        f.write(md)

if __name__ == "__main__":
    plot_divergence()
    plot_streamgraph()
    make_markdown_table()
    print("Visualizations created.")
