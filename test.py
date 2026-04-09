import gzip
import json

def peek_file(path, is_gzip=True):
    open_func = gzip.open if is_gzip else open
    mode = "rt" if is_gzip else "r"
    with open_func(path, mode) as f:
        line = f.readline()
        return json.loads(line) if line else None

print("原始数据 (matt_final) 结构:", list(peek_file("matt_final.gz.jsonl").keys()))
print("元数据 (matt) 结构:", list(peek_file("matt.jsonl", is_gzip=False).keys()))