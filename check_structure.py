import gzip
import json

# Quick inspection of the data
with gzip.open("matt_final.gz.jsonl", "rt") as f:
    for i, line in enumerate(f):
        if i >= 3:  # Check first 3 documents
            break
        jline = json.loads(line)
        
        print(f"=== Document {i} ===")
        print(f"Keys: {jline.keys()}")
        
        # Check the content field
        if "content" in jline:
            content = jline["content"]
            print(f"Content type: {type(content)}")
            
            if isinstance(content, list):
                print(f"Number of items: {len(content)}")
                print(f"First 3 items: {content[:3]}")
            elif isinstance(content, str):
                print(f"First 500 chars: {content[:500]}")
        
        # Check for other text fields
        if "full_text" in jline:
            print(f"full_text (first 500 chars): {jline['full_text'][:500]}")
        
        print("\n")