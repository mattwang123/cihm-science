import gzip
import json
import string
import re
import os

try:
    import nltk
    from nltk.corpus import stopwords
    nltk.download('stopwords', quiet=True)
    stop_words = set(stopwords.words('english'))
except ImportError:
    print("NLTK not found. Please ensure it's installed.")
    stop_words = set()

def clean_text(text):
    # Lowercase
    text = text.lower()
    
    # OCR Noise cleanup
    # Replace long s 'ſ' with 's'
    text = text.replace('ſ', 's')
    
    # Common OCR word replacements
    ocr_map = {
        r'\bfame\b': 'same',
        r'\bthefe\b': 'these',
        r'\bthofe\b': 'those',
        r'\bfee\b': 'see',
        r'\bfome\b': 'some'
    }
    for bad, good in ocr_map.items():
        text = re.sub(bad, good, text)
        
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Tokenize by splitting and remove stopwords
    tokens = text.split()
    if stop_words:
        tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    else:
        tokens = [w for w in tokens if len(w) > 2]
    
    return " ".join(tokens)

def process_file(in_path, out_path):
    print(f"Starting preprocessing from {in_path} to {out_path}...", flush=True)
    count_processed = 0
    count_kept = 0
    
    with gzip.open(in_path, "rt", encoding="utf-8") as f_in, \
         open(out_path, "w", encoding="utf-8") as f_out:
        
        for line in f_in:
            count_processed += 1
            if count_processed % 1000 == 0:
                print(f"Read {count_processed} lines, kept {count_kept}...", flush=True)

            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
                
            hathi = data.get("hathi_meta", {})
            year_str = hathi.get("rights_date_used")
            title = hathi.get("title", "")
            content = data.get("content", "")
            
            if not year_str or not str(year_str).isdigit() or not content:
                continue
                
            year = int(year_str)
            if not (1650 <= year <= 1850):
                continue
                
            decade = str(year)[:3] + "0s"
            
            # If content is a list of strings
            if isinstance(content, list):
                content = " ".join(content)
                
            # Basic sanity check
            if not isinstance(content, str):
                continue
                  
            cleaned = clean_text(content)
            
            # Truncating content size if it gets outrageously large? Let's just keep full clean content for now.
            out_obj = {
                "year": year,
                "decade": decade,
                "title": title,
                "clean_text": cleaned
            }
            f_out.write(json.dumps(out_obj) + "\n")
            count_kept += 1
                
    print(f"Completed! Total documents processed: {count_processed}. Documents kept: {count_kept}")

if __name__ == "__main__":
    process_file("../matt_final.gz.jsonl", "cleaned_corpus.jsonl")
