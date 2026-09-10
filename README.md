1. # LLM Fake News Detector
    
    Executes real-time, concurrent NLP inference across Baseline, LSTM, and BERT models to detect semantic anomalies and classify fabricated text payloads.
    
2. **Visuals (Screenshot / GIF):**
    
3. **The Problem**
    
    Keyword-based content moderation is fundamentally flawed when addressing modern, syntactically coherent misinformation. This system solves the challenge of evaluating textual integrity by benchmarking sequential memory (LSTM) against deep bidirectional context (BERT) in real-time, providing immediate comparative metrics on inference accuracy and semantic consistency.
    
      
    
4. **Architecture:**
    
      
    

Code snippet

```
flowchart LR
    Client[Web Client] -->|POST Text Payload| Flask[Flask WSGI Server]
    
    subgraph Inference Engine
        Flask -->|Raw Text| Preprocessor[text_utilization.py]
        Preprocessor --> Tokenizer[Vectorization / Tokenization]
        
        Tokenizer --> Baseline[Baseline Classifier]
        Tokenizer --> LSTM[LSTM Neural Network]
        Tokenizer --> BERT[BERT Transformer]
    end
    
    Baseline -->|Confidence Score| Registry[model_registry.py]
    LSTM -->|Confidence Score| Registry
    BERT -->|Confidence Score| Registry
    
    Registry -->|Aggregated Benchmarks| Classifier[classifier.py]
    Classifier -->|JSON Response| Flask
    Flask -->|Renders Jinja Template| Client
```

6. **Quickstart:**
    
      
    

Bash

```
git clone https://github.com/vwdshka/LLM-Fake-News-Detector.git
cd LLM-Fake-News-Detector && pip install -r requirements.txt
python app.py
```

7. **Design decisions:**
    
      
    

- **Flask for the Application Layer:** Chosen as a lightweight WSGI framework to serve the UI (`templates/`, `static/`) and handle incoming text payloads. Because the primary bottleneck in this system is model inference (CPU/GPU bound) rather than network I/O, Flask provides a highly effective, low-overhead routing layer without the bloat of larger MVC frameworks.
    
      
    
- **Concurrent Multi-Model Benchmarking:** The core value proposition of this architecture is executing inference against a traditional Baseline, an LSTM (Long Short-Term Memory) network, and a BERT (Bidirectional Encoder Representations from Transformers) model simultaneously. This allows researchers and end-users to immediately evaluate the trade-off between the rapid execution of sequential RNNs and the deep, context-aware accuracy of transformer attention mechanisms.
    
      
    
- **Modular Registry Pattern (`model_registry.py` & `classifier.py`):** The orchestration layer is strictly decoupled from the neural network logic. Implementing a model registry ensures adherence to the Open/Closed Principle—introducing newer LLM architectures (e.g., RoBERTa, LLaMA) requires zero modifications to the underlying Flask routing or HTML templates, simply a new class registration in the backend.
    
      
    
- **Custom Text Utilization Pipeline:** The `text_utilization.py` module centralizes preprocessing tasks (stop-word removal, stemming, tokenization, and padding). Isolating this pipeline guarantees that all three disparate models receive uniformly structured tensor inputs, eliminating data leakage and ensuring scientifically valid benchmark comparisons.
