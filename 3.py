import re
import string
import nltk
import spacy
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Ensure necessary NLTK packages are available
downloads = ['punkt', 'punkt_tab', 'stopwords']
for pkg in downloads:
    nltk.download(pkg, quiet=True)

# Load spaCy model for advanced lemmatization
# (Ensure you've run: python -m spacy download en_core_web_sm)
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading spaCy model...")
    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

# Sample corpus containing realistic, "noisy" data
corpus = [
    "In modern cluster computing, heterogeneous architectures are utilized to maximize throughput! 🚀",
    "Performance analysis of sequential vs. parallel processing shows a 45% decrease in execution time for heavy workloads.",
    "Check out the allocation logs at https://cluster-node.local/logs. Email admin@cluster.local for access.",
    "We implemented a Random Forest model to manage thermal bottlenecks effectively across 1,000 nodes."
]

def preprocess_pipeline(text):
    print(f"Original Text:\n   {text}")
    
    # 1. Lowercasing: Standardize case to treat "Cluster" and "cluster" the same
    text_lower = text.lower()
    
    # 2. Noise Removal (URLs, Emails, and special characters using RegEx)
    text_no_urls = re.sub(r'http\S+|www\S+|https\S+', '<URL>', text_lower)
    text_no_emails = re.sub(r'\S+@\S+', '<EMAIL>', text_no_urls)
    
    # 3. Punctuation & Number Removal
    # Removing punctuation using string translation
    text_no_punct = text_no_emails.translate(str.maketrans('', '', string.punctuation))
    # Optionally removing digits (depends on the NLP task, but standard for basic modeling)
    text_no_numbers = re.sub(r'\d+', '', text_no_punct)
    
    # 4. Tokenization (NLTK)
    # Splitting the cleaned string into individual word tokens
    tokens = nltk.word_tokenize(text_no_numbers)
    
    # 5. Stopword Removal (NLTK)
    # Removing common words that add little semantic value (the, is, in, at)
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    print(f"Cleaned & Filtered Tokens:\n   {filtered_tokens}")
    
    # 6. Stemming (NLTK)
    # Chopping words down to their root form (often crude, e.g., 'computing' -> 'comput')
    stemmer = PorterStemmer()
    stemmed_tokens = [stemmer.stem(word) for word in filtered_tokens]
    print(f"Stemmed Tokens (NLTK):\n   {stemmed_tokens}")
    
    # 7. Lemmatization (spaCy)
    # Reducing words to their dictionary base form using contextual analysis
    # We join the filtered tokens back to a string for spaCy to process contextually
    doc = nlp(" ".join(filtered_tokens))
    lemmatized_tokens = [token.lemma_ for token in doc]
    print(f"Lemmatized Tokens (spaCy):\n   {lemmatized_tokens}")
    print("-" * 75)

if __name__ == "__main__":
    print("=" * 75)
    print("STARTING CORPUS PRE-PROCESSING PIPELINE")
    print("=" * 75, "\n")
    
    for i, sentence in enumerate(corpus, 1):
        print(f"--- Document {i} ---")
        preprocess_pipeline(sentence)