import re
import string

def clean_text(text):
    '''
    Standardizes text for ML models.
    '''
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    text = re.sub(r'<.*?>', '', text)
    
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    return text