#English Fake News Detection Dataset

import kagglehub
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from collections import Counter
import re
import string
import matplotlib.pyplot as plt

# Download latest version
path = kagglehub.dataset_download("miadul/english-fake-news-detection-dataset")

# Find the CSV file in the downloaded directory
for fname in os.listdir(path):
    if fname.endswith(".csv"):
        file_path = os.path.join(path, fname)
        df = pd.read_csv(file_path)
        break

# Step 1: count fake vs real news for each channel
grouped_data = df.groupby(['source', 'label']).size().reset_index(name='count')


# Step 2: Count total news per source
source_counts = df['source'].value_counts()

# Step 3: Generate pie charts
plt.figure(figsize=(15, 10))

for i, source in enumerate(source_counts.index):
    subset = df[df['source'] == source]
    label_counts = subset['label'].value_counts()
    
    plt.subplot(2, 3, i + 1)  # 2 rows, 3 columns
    plt.pie(label_counts, labels=label_counts.index, autopct='%1.1f%%', startangle=140, colors=['lightcoral', 'lightgreen'])
    plt.title(source)

plt.suptitle('Fake vs Real News by Source', fontsize=16)
plt.tight_layout()
plt.subplots_adjust(top=0.9)
plt.show()
#_______________________________________________________________________________

# Step 1: Filter only fake news
fake_df = df[df['label'] == 'Fake']  

# Step 2: Combine all text into one string
#fake_df = fake_df['body_text']+fake_df['headline']
all_text = ' '.join(fake_df['body_text'].astype(str).values)

# Step 3: Clean and tokenize text
all_text = all_text.lower()
all_text = re.sub(f"[{re.escape(string.punctuation)}]", "", all_text) #removing all symbols
all_text = re.sub(r'\d+', '', all_text) #removing all numbers
words = all_text.split() #splits the text into separate words

# Step 4: Remove stopwords using sklearn's stopword list (the,a, of, for, etc)
filtered_words = [word for word in words if word not in ENGLISH_STOP_WORDS]

# Step 4.1: Define custom irrelevant words to remove
custom_irrelevant_words = {'remains', 'various', 'parts', 'city', 'morning'} 


# Step 4.2: Filter them out too
filtered_words = [
    word for word in filtered_words
    if word not in custom_irrelevant_words]


# Step 5: Count most common words
word_counts = Counter(filtered_words)
most_common = word_counts.most_common(13)
# Unpack words and counts
words, counts = zip(*most_common)


# Normalize counts for the gauge length
max_count = most_common[0][1]
scale = 40  # max bar length in characters

# Display each word with its mini-bar and count
print("Most common words in fake news:")
for word, count in most_common:
    bar = '▇' * int((count / max_count) * scale)
    print(f"{word:15} {bar:<40} {count}")