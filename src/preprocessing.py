import re
import html
import unicodedata

def normalize_for_duplicate_check(text):
    if text is None:
        return ""
    text = str(text)
    
    # 3. HTML-unescape
    text = html.unescape(text)
    
    # 2. Unicode normalization NFKC
    text = unicodedata.normalize("NFKC", text)
    
    # 4. Remove zero-width characters
    # Zero-width space, non-joiner, joiner, word joiner, byte order mark
    text = re.sub(r'[\u200B\u200C\u200D\u2060\uFEFF]', '', text)
    
    # 5. Case-insensitive
    text = text.casefold()
    
    # 6 & 7. Collapse whitespace and strip
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def clean_reddit_text(text):
    if text is None:
        return ""
    text = str(text)
    
    # 1. HTML unescape
    text = html.unescape(text)
    
    # 2. Unicode normalize
    text = unicodedata.normalize("NFKC", text)
    
    # 3. Remove zero-width
    text = re.sub(r'[\u200B\u200C\u200D\u2060\uFEFF]', '', text)
    
    # 4. Replace URLs with [URL]
    # Match standard http/https and markdown links
    # For Markdown links: [text](url) -> text
    text = re.sub(r'\[([^\]]+)\]\((https?://[^\s)]+)\)', r'\1', text)
    # Generic URLs
    text = re.sub(r'https?://\S+|www\.\S+', '[URL]', text)
    
    # 5. Replace Reddit usernames
    text = re.sub(r'(?<!\w)/?u/[A-Za-z0-9_-]+', '[USER]', text, flags=re.IGNORECASE)
    
    # 6. Replace subreddit references
    text = re.sub(r'(?<!\w)/?r/[A-Za-z0-9_-]+', '[SUBREDDIT]', text, flags=re.IGNORECASE)
    
    # 7 & 8. Normalize whitespace and strip
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def mask_condition_names(text):
    if text is None:
        return ""
    text = str(text)
    
    patterns = [
        r'\badhd\b',
        r'\battention[- ]deficit(?: hyperactivity)? disorder\b',
        r'\bgeneralized anxiety disorder\b',
        r'\banxiety disorder\b',
        r'\banxiety\b',
        r'\bbipolar(?:\s+disorder)?\b',
        r'\bbpd\b',
        r'\bborderline personality(?: disorder)?\b',
        r'\bmajor depressive disorder\b',
        r'\bdepressive disorder\b',
        r'\bdepression\b',
        r'\bocd\b',
        r'\bobsessive[- ]compulsive(?: disorder)?\b',
        r'\bptsd\b',
        r'\bpost[- ]traumatic stress disorder\b'
    ]
    
    # Combine patterns for performance
    combined_pattern = '|'.join(patterns)
    
    text = re.sub(combined_pattern, '[CONDITION]', text, flags=re.IGNORECASE)
    
    # Normalize whitespace in case replacements left double spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text
