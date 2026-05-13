import nltk
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag
from nltk.chunk import RegexpParser
from nltk.corpus import wordnet

# Ensure required NLTK resources are available
# Updated downloads list
downloads = ['punkt', 'punkt_tab', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'wordnet']
for pkg in downloads:
    nltk.download(pkg, quiet=True)

def get_verb_synonyms(verb):
    """Logic to fetch up to 3 unique synonyms for a given verb using WordNet."""
    synonyms = set()
    
    # Loop through WordNet synsets specifically looking for verbs
    for syn in wordnet.synsets(verb, pos=wordnet.VERB):
        for lemma in syn.lemmas():
            # Logic: Avoid adding the original word itself
            if lemma.name().lower() != verb.lower():
                # Replace underscores with spaces for readability
                synonyms.add(lemma.name().replace('_', ' '))
    
    # Convert the set back to a list and return up to 3 items
    return list(synonyms)[:3]

def process_and_extract(text):
    print(f"Original Text:\n  {text}\n")
    
    # 1. Tokenization and POS Tagging
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)
    
    # 2. Programming Logic: Extracting Noun Phrases (NP)
    # Rule: An optional determinant/adjective followed by one or more nouns
    chunk_grammar = "NP: {<DT>?<JJ>*<NN.*>+}"
    chunk_parser = RegexpParser(chunk_grammar)
    
    # Parse the tagged text
    tree = chunk_parser.parse(tagged)
    
    print("--- Extracted Noun Phrases (Concepts) ---")
    for subtree in tree.subtrees():
        if subtree.label() == 'NP':
            # Rebuild the phrase from the chunked tuples
            phrase = " ".join([word for word, tag in subtree.leaves()])
            print(f" - {phrase}")
            
    print("\n--- Verb Synonym Logic ---")
    verbs = [word for word, tag in tagged if tag.startswith('VB')]
    
    for verb in verbs:
        synonyms = get_verb_synonyms(verb)
        # Logic: Check if the list is empty and handle accordingly
        if synonyms:
            print(f"Found verb: '{verb}' -> Try these alternatives: {', '.join(synonyms)}")
        else:
            print(f"Found verb: '{verb}' -> No common alternatives found in WordNet.")

if __name__ == "__main__":
    # Sample text utilizing technical vocabulary 
    sample_sentence = "The intelligent system manages the complex heterogeneous clusters and processes massive datasets."
    process_and_extract(sample_sentence)