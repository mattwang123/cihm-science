import json
from collections import Counter

years = []
titles = []

# 读取元数据
with open('../matt.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line)
        hathi = data.get('hathi_meta', {})
        year = hathi.get('rights_date_used')
        if year:
            years.append(year)
        titles.append(hathi.get('title', ''))

# 统计每十年的分布 (仅针对 1650-1850)
decades = Counter([y[:3] + '0s' for y in years if y.isdigit() and 1650 <= int(y) <= 1850])

print("1650-1850 文档年代分布：")
for decade, count in sorted(decades.items()):
    print(f"{decade}: {count} 篇")

# 统计标题高频词 (去除常用虚词)
words = []
stopwords = {'the', 'of', 'and', 'in', 'to', 'a', 'by', 'on', 'with', 'for', 'is', 'as', 'an'}
for t in titles:
    t_words = [w.strip('.,()":;') for w in t.lower().split() if w.strip('.,()":;') not in stopwords and len(w) > 2]
    words.extend(t_words)

print("\n标题中最常出现的关键词 Top 10：")
print(Counter(words).most_common(30))