import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
import heapq

# Ensure all required NLTK data is downloaded safely
downloads = ['punkt', 'punkt_tab', 'stopwords', 'vader_lexicon']
for pkg in downloads:
    nltk.download(pkg, quiet=True)

def app_summarize_text(text, num_sentences=2):
    """Application 1: Extractive summarization using frequency scoring."""
    stop_words = set(stopwords.words('english'))
    words = word_tokenize(text.lower())
    
    # Calculate word frequencies, ignoring stopwords and punctuation
    word_frequencies = {}
    for word in words:
        if word.isalnum() and word not in stop_words:
            if word not in word_frequencies:
                word_frequencies[word] = 1
            else:
                word_frequencies[word] += 1
                
    # Normalize frequencies by dividing by the maximum frequency
    maximum_frequency = max(word_frequencies.values()) if word_frequencies else 1
    for word in word_frequencies.keys():
        word_frequencies[word] = (word_frequencies[word] / maximum_frequency)
        
    # Score sentences based on the words they contain
    sentence_list = sent_tokenize(text)
    sentence_scores = {}
    for sent in sentence_list:
        for word in word_tokenize(sent.lower()):
            if word in word_frequencies:
                # Penalize overly long sentences to keep the summary concise
                if len(sent.split(' ')) < 30: 
                    if sent not in sentence_scores:
                        sentence_scores[sent] = word_frequencies[word]
                    else:
                        sentence_scores[sent] += word_frequencies[word]
                        
    # Extract the highest scoring sentences
    summary_sentences = heapq.nlargest(num_sentences, sentence_scores, key=sentence_scores.get)
    return ' '.join(summary_sentences)

def app_analyze_sentiment(text):
    """Application 2: Sentiment analysis using VADER."""
    sia = SentimentIntensityAnalyzer()
    scores = sia.polarity_scores(text)
    
    # Determine overall sentiment label based on the compound score
    if scores['compound'] >= 0.05:
        label = "Positive [🟢]"
    elif scores['compound'] <= -0.05:
        label = "Negative [🔴]"
    else:
        label = "Neutral  [⚪]"
        
    return scores, label

if __name__ == "__main__":
    # A sample corpus for the application to process
    sample_corpus = """
    Artificial Intelligence and machine learning orchestrators are rapidly transforming modern cluster computing. 
    Many developers are highly excited about the automation of repetitive, mundane tasks, which allows them to focus on creative problem-solving. 
    However, there is also significant anxiety regarding thermal bottlenecks and the ethical implications of unchecked AI systems. 
    Companies must navigate this transition carefully to avoid severe hardware failures. 
    Ultimately, the successful integration of these systems depends on a balanced approach that prioritizes efficiency.
    """
    
    print("="*75)
    print(" NLP APPLICATION: TEXT INSIGHTS & SUMMARIZATION ENGINE")
    print("="*75)
    
    print("\n[1] ORIGINAL CORPUS:")
    print(sample_corpus.strip())
    
    print("\n" + "-"*75)
    print("[2] APP MODULE 1: AUTOMATIC SUMMARIZER")
    summary = app_summarize_text(sample_corpus, num_sentences=2)
    print(f"Generated Summary (Top 2 Sentences):\n -> {summary}")
    
    print("\n" + "-"*75)
    print("[3] APP MODULE 2: SENTIMENT ANALYSIS")
    
    # Analyze the whole document
    doc_scores, doc_label = app_analyze_sentiment(sample_corpus)
    print(f"Overall Corpus Sentiment: {doc_label}")
    print(f"Detailed Scores -> Positive: {doc_scores['pos']:.2f} | Negative: {doc_scores['neg']:.2f} | Neutral: {doc_scores['neu']:.2f} | Compound: {doc_scores['compound']:.2f}")
    
    # Analyze just the extracted summary
    sum_scores, sum_label = app_analyze_sentiment(summary)
    print(f"\nSummary Sentiment:        {sum_label}")
    print("="*75)