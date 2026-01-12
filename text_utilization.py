import re
import string
from typing import Optional

class TextPreprocessor:
    def __init__(self):
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
        self.html_pattern = re.compile(r'<.*?>')
        self.punct_pattern = re.compile(f'[{re.escape(string.punctuation)}]')
        self.source_pattern = re.compile(r'^.{0,35}\s(–|-|—)\s')

    def clean(self, text: str) -> str:
        if not text:
            return ""

        text = str(text).lower().strip()
        match = self.source_pattern.match(text)
        if match:
            text = text[match.end():]
        
        text = self.url_pattern.sub('', text)
        text = self.html_pattern.sub('', text)
        text = self.punct_pattern.sub('', text)
        
        return text.strip()