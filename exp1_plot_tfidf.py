import pandas as pd
import matplotlib.pyplot as plt
import re
import os

# ---------------------------------------------------------
# 1. Nature-Style Matplotlib Configuration
# ---------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9,
    "ytick.labelsize": 10,
    "figure.dpi": 300,
    "figure.facecolor": "white"
})

COLOR_PRE_1800 = '#3C5488'  # NPG Dark Blue
COLOR_POST_1800 = '#E64B35' # NPG Red

def parse_tfidf_string(tfidf_str):
    """Parses 'word (score), word (score)' into a list of tuples."""
    if pd.isna(tfidf_str) or tfidf_str == "N/A":
        return []
    matches = re.findall(r'([a-zA-Z-]+)\s*\(([0-9.]+)\)', tfidf_str)
    return [(m[0], float(m[1])) for m in matches]

def main():
    csv_file = "semantic_drift_tfidf.csv"
    if not os.path.exists(csv_file):
        print(f"Error: Could not find '{csv_file}'.")
        return

    df = pd.read_csv(csv_file)
    
    # Define the order of words to plot
    query_words = ["philosophy", "science", "experiment", "system"]
    queries = [q for q in query_words if q in df['Query'].values]
    n_queries = len(queries)
    
    if n_queries == 0:
        print("No matching queries found in data.")
        return

    # REVISED: 2 Rows (Eras) and N Columns (Queries)
    fig, axes = plt.subplots(nrows=2, ncols=n_queries, figsize=(3.5 * n_queries, 7), sharey=False)
    fig.suptitle("The Lexical Shift: Contextual Redefinition of Scientific Terminology", 
                 fontweight='bold', fontsize=14, y=1.05)

    for i, query in enumerate(queries):
        sub = df[df['Query'] == query]
        
        era1_str = sub[sub['Period'] == 'Pre-1800 (Unified Era)']['Top 5 TF-IDF Context Words'].values[0]
        era2_str = sub[sub['Period'] == '1800-1850 (Specialized Era)']['Top 5 TF-IDF Context Words'].values[0]

        era1_data = parse_tfidf_string(era1_str)[::-1]
        era2_data = parse_tfidf_string(era2_str)[::-1]

        # In a 2xN grid, axes are indexed as [row, col]
        ax_top = axes[0, i]
        ax_bottom = axes[1, i]

        # --- TOP ROW: Pre-1800 ---
        if era1_data:
            words1, scores1 = zip(*era1_data)
            ax_top.barh(words1, scores1, color=COLOR_PRE_1800, alpha=0.9, height=0.6)
            ax_top.grid(axis='x', linestyle='--', alpha=0.3)
            ax_top.set_title(query.capitalize(), pad=10, fontsize=12) # Column Header
            
        # Row Label for the first plot in the top row
        if i == 0:
            ax_top.set_ylabel("Pre-1800\n(Unified Era)", fontweight='bold', color='dimgray', rotation=0, labelpad=60, va='center')

        # --- BOTTOM ROW: 1800-1850 ---
        if era2_data:
            words2, scores2 = zip(*era2_data)
            ax_bottom.barh(words2, scores2, color=COLOR_POST_1800, alpha=0.9, height=0.6)
            ax_bottom.grid(axis='x', linestyle='--', alpha=0.3)
            ax_bottom.set_xlabel("TF-IDF Score")

        # Row Label for the first plot in the bottom row
        if i == 0:
            ax_bottom.set_ylabel("1800-1850\n(Specialized Era)", fontweight='bold', color='dimgray', rotation=0, labelpad=60, va='center')

        # Clean up formatting for all subplots
        for ax in [ax_top, ax_bottom]:
            ax.spines['bottom'].set_color('#cccccc')
            ax.spines['left'].set_color('#cccccc')

    plt.tight_layout(pad=2.0)
    
    output_filename = "semantic_context_horizontal_grid.png"
    plt.savefig(output_filename, bbox_inches='tight')
    plt.close()
    
    print(f"Horizontal master grid plot successfully saved as {output_filename}")

if __name__ == "__main__":
    main()