import nltk
from nltk.corpus import gutenberg, brown, inaugural
from nltk.corpus import stopwords

# Ensure all necessary corpora and tokenizers are downloaded
# Including punkt_tab to prevent the error you saw earlier!
downloads = ['gutenberg', 'brown', 'inaugural', 'stopwords', 'punkt_tab']
for pkg in downloads:
    nltk.download(pkg, quiet=True)

def get_top_words(words, n=5):
    """Finds the most frequent words, excluding stopwords and punctuation."""
    stop_words = set(stopwords.words('english'))
    # Keep only alphabetical words that are not in the stopwords list
    valid_words = [w.lower() for w in words if w.isalpha() and w.lower() not in stop_words]
    
    # Calculate frequency distribution
    freq_dist = nltk.FreqDist(valid_words)
    return [word for word, freq in freq_dist.most_common(n)]

def analyze_corpus(corpus_name, words, sents):
    """Calculates and prints core NLP metrics for a given corpus."""
    num_words = len(words)
    num_sents = len(sents)
    
    # Lowercase all words to get an accurate unique vocabulary count
    num_vocab = len(set(w.lower() for w in words))
    
    # Lexical diversity: Unique words divided by total words
    lexical_diversity = round(num_vocab / num_words, 4)
    top_words = get_top_words(words)
    
    print(f"--- Analysis of {corpus_name} ---")
    print(f"Total Words:         {num_words:,}")
    print(f"Total Sentences:     {num_sents:,}")
    print(f"Vocabulary Size:     {num_vocab:,}")
    print(f"Lexical Diversity:   {lexical_diversity} (Higher = richer vocabulary)")
    print(f"Top 5 Theme Words:   {', '.join(top_words)}\n")

if __name__ == "__main__":
    print("Starting Corpus Analysis...\n")
    print("=" * 50, "\n")
    
    # 1. Literature Corpus 
    hamlet_words = gutenberg.words('shakespeare-hamlet.txt')
    hamlet_sents = gutenberg.sents('shakespeare-hamlet.txt')
    analyze_corpus("Gutenberg (Shakespeare's Hamlet)", hamlet_words, hamlet_sents)
    
    # 2. News/Journalism Corpus 
    news_words = brown.words(categories='news')
    news_sents = brown.sents(categories='news')
    analyze_corpus("Brown Corpus (News Category)", news_words, news_sents)
    
    # 3. Political Speech Corpus 
    wash_words = inaugural.words('1789-Washington.txt')
    wash_sents = inaugural.sents('1789-Washington.txt')
    analyze_corpus("Inaugural Address (Washington 1789)", wash_words, wash_sents)