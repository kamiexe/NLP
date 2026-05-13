import nltk
import spacy
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data (only needs to be run once)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

# Load spaCy's English language model
nlp = spacy.load("en_core_web_sm")

# Sample text for the assignment
sample_text = "Natural Language Processing is a fascinating field of Artificial Intelligence. Apple is planning to build a new research center in Seattle, Washington by 2027."

def process_with_nltk(text):
    print("--- NLTK Processing ---")
    
    # 1. Tokenization
    tokens = word_tokenize(text)
    print(f"Tokens: {tokens}\n")
    
    # 2. Stopword Removal
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word.lower() not in stop_words and word.isalnum()]
    print(f"Filtered Tokens (No Stopwords/Punctuation): {filtered_tokens}\n")

def process_with_spacy(text):
    print("--- spaCy Processing ---")
    doc = nlp(text)
    
    # 1. Part-of-Speech (POS) Tagging and Lemmatization
    print(f"{'Text':<15} | {'Lemma':<15} | {'POS':<10}")
    print("-" * 45)
    for token in doc[:8]: # Limiting to first 8 words for a clean output table
        print(f"{token.text:<15} | {token.lemma_:<15} | {token.pos_:<10}")
    print("\n")
    
    # 2. Named Entity Recognition (NER)
    print("Named Entities:")
    for ent in doc.ents:
        print(f"- {ent.text} ({ent.label_})")

if __name__ == "__main__":
    print(f"Original Text: {sample_text}\n")
    process_with_nltk(sample_text)
    process_with_spacy(sample_text)