import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os

# ---------------------------------------------------------
# 1. Nature-Style Matplotlib Configuration
# ---------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 300,
    "figure.facecolor": "white"
})

NPG_COLORS = ['#3C5488', '#E64B35'] # Dark Blue, Red

# ---------------------------------------------------------
# Figure 1: Title Vocabulary vs. Content Diversity
# ---------------------------------------------------------
def plot_macro_entropy_divergence(output_dir):
    try:
        df_entropy = pd.read_csv("exp2_bertopic_entropy_per_decade.csv")
        df_terms = pd.read_csv("exp2_broad_terms_per_decade.csv")
    except FileNotFoundError as e:
        print(f"Skipping Figure 1: {e}")
        return

    df_terms['Decade'] = df_terms['decade'].apply(lambda d: int(str(d)[:4]))
    df = pd.merge(df_entropy, df_terms, on="Decade", how="inner")
    years = df['Decade'].values

    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.set_xlabel('Decade', fontweight='bold')
    ax1.set_ylabel('Title Frequency (Broad Terms)', color=NPG_COLORS[0], fontweight='bold')
    line1 = ax1.plot(years, df['broad_term_count'], color=NPG_COLORS[0], marker='o', 
                     markersize=6, linewidth=2, label='Broad Titles')
    ax1.tick_params(axis='y', labelcolor=NPG_COLORS[0])
    
    ax2 = ax1.twinx()  
    ax2.set_ylabel('Content Diversity (Shannon Entropy)', color=NPG_COLORS[1], fontweight='bold')  
    line2 = ax2.plot(years, df['Shannon_Entropy'], color=NPG_COLORS[1], marker='s', 
                     markersize=6, linewidth=2, linestyle='--', label='Internal Entropy')
    ax2.tick_params(axis='y', labelcolor=NPG_COLORS[1])

    ax1.axvspan(1780, 1820, color='gray', alpha=0.1) 
    ax1.text(1800, max(df['broad_term_count'])*0.85, 'Transition', 
             ha='center', va='center', color='dimgray', fontsize=10, fontweight='bold')

    ax1.grid(True, axis='x', linestyle='--', alpha=0.3)
    ax1.set_xticks(np.arange(1650, 1860, 20))
    ax1.set_xlim(1640, 1860)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)

    plt.title("Figure 1: Title Vocabulary vs. Content Diversity (1650-1850)", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig1_entropy_divergence.png"), bbox_inches='tight')
    plt.close()

# ---------------------------------------------------------
# Figure 2: Curated Heatmap
# ---------------------------------------------------------
def plot_curated_heatmap(output_dir):
    try:
        df = pd.read_csv("exp2_bertopic_topics_over_time.csv")
    except FileNotFoundError as e:
        print(f"Skipping Figure 2: {e}")
        return

    target_topics = [0, 1, 10, 14, 17, 3, 7]
    clean_df = df[df['Topic'].isin(target_topics)].copy()

    topic_totals = clean_df.groupby('Topic')['relative_prevalence'].sum().sort_values(ascending=False)
    ranked_topic_ids = topic_totals.index.tolist()

    label_dict = {}
    for t_id in ranked_topic_ids:
        sub = clean_df[clean_df['Topic'] == t_id]
        if not sub.empty:
            raw_words = sub['Words'].iloc[0].split(", ")[:4] 
            label_dict[t_id] = f"Topic {t_id}: {', '.join(raw_words)}"

    clean_df['Y_Label'] = clean_df['Topic'].map(label_dict)
    clean_df['Percentage'] = clean_df['relative_prevalence'] * 100

    pivot_df = clean_df.pivot(index='Y_Label', columns='Timestamp', values='Percentage').fillna(0)

    valid_columns = [col for col in pivot_df.columns if 1700 <= col <= 1850]
    pivot_df = pivot_df[valid_columns]

    ordered_labels = [label_dict[t_id] for t_id in ranked_topic_ids if t_id in label_dict]
    pivot_df = pivot_df.reindex(ordered_labels)

    plt.figure(figsize=(10, 5.5)) 
    
    ax = sns.heatmap(pivot_df, 
                     annot=False,          
                     cmap="Reds",         
                     linewidths=0.5,      
                     linecolor='white',
                     cbar_kws={'label': 'Relative Prevalence (%)'})

    ax.set_title('Figure 2: Trajectories of Key Sub-Disciplines (Ranked by Total Volume)', pad=20)
    ax.set_xlabel('Decade', fontweight='bold', labelpad=15)
    ax.set_ylabel('Sub-Disciplines', fontweight='bold', labelpad=15)
    
    plt.yticks(rotation=0) 
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig2_curated_heatmap.png"), bbox_inches='tight')
    plt.close()

# ---------------------------------------------------------
# Figure 3: 100% Stacked Streamgraph (All Topics with Legend)
# ---------------------------------------------------------
def plot_all_topics_streamgraph(output_dir):
    try:
        df = pd.read_csv("exp2_bertopic_topics_over_time.csv")
    except FileNotFoundError as e:
        print(f"Skipping Figure 3: {e}")
        return

    # Convert to percentage
    df['Percentage'] = df['relative_prevalence'] * 100

    # Pivot the data (Rows = Decades, Columns = Topics)
    pivot_df = df.pivot(index='Timestamp', columns='Topic', values='Percentage').fillna(0)

    # Ensure all decades are present continuously from 1650 to 1850
    all_decades = list(range(1650, 1860, 10))
    pivot_df = pivot_df.reindex(all_decades, fill_value=0)

    # Prepare data for stackplot
    x = pivot_df.index.values
    y = [pivot_df[col].values for col in pivot_df.columns]
    
    # Format labels for the legend (e.g., "Topic 0", "Topic 1")
    labels = [f"Topic {col}" for col in pivot_df.columns]

    # Adjusted figure size slightly to accommodate the massive external legend
    fig, ax = plt.subplots(figsize=(11, 6.5))

    # Generate a massive, distinct color palette for all ~50 topics
    colors = plt.cm.tab20(np.linspace(0, 1, len(pivot_df.columns)))

    # Plot the stacked streamgraph
    ax.stackplot(x, y, labels=labels, baseline='zero', colors=colors, alpha=0.9, edgecolor='none')

    ax.set_title('Figure 3: Total Corpus Composition (100% Stacked Streamgraph)', pad=20)
    ax.set_xlabel('Decade', fontweight='bold', labelpad=15)
    ax.set_ylabel('Relative Prevalence (100% Total)', fontweight='bold', labelpad=15)
    
    # Lock the axes to exactly 0-100% and the correct years
    ax.set_xlim(1650, 1850)
    ax.set_ylim(0, 100)

    ax.grid(True, axis='x', linestyle='--', alpha=0.3)

    # Adding the comprehensive legend *outside* the plot on the right
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), ncol=2, 
              fontsize=7, title="Topic IDs", title_fontproperties={'weight':'bold'}, frameon=False)
    
    # bbox_inches='tight' forces Matplotlib to expand the saved image to fit the external legend
    plt.savefig(os.path.join(output_dir, "fig3_streamgraph_all_topics.png"), bbox_inches='tight')
    plt.close()

# ---------------------------------------------------------
# Main Execution
# ---------------------------------------------------------
def main():
    output_dir = "final_plots"
    os.makedirs(output_dir, exist_ok=True)
    
    plot_macro_entropy_divergence(output_dir)
    plot_curated_heatmap(output_dir)
    plot_all_topics_streamgraph(output_dir)
    
    print(f"Success. All figures saved to ./{output_dir}/")

if __name__ == "__main__":
    main()