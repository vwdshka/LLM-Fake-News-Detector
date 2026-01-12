import threading
import logging
import time
from typing import Dict, Any

from config import Config
from text_utilization import TextPreprocessor
from model_interface import ModelStatus
from model_registry import SklearnModel, BertModelWrapper, LstmModelWrapper

logger = logging.getLogger(__name__)

class ModelOrchestrator:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        
        # Registry: easier to add new models here without touching logic below
        self.models = [
            SklearnModel(Config),
            BertModelWrapper(Config),
            LstmModelWrapper(Config)
        ]
        
        # Start background loading
        self._start_loader_thread()

    def _start_loader_thread(self):
        thread = threading.Thread(target=self._load_all_models, daemon=True)
        thread.start()

    def _load_all_models(self):
        start_time = time.time()
        
        for model in self.models:
            model.load()
            

    def get_system_status(self) -> Dict[str, Any]:
        return {
            "models": [m.get_status() for m in self.models],
            "global_ready": any(m.status == ModelStatus.READY for m in self.models)
        }

    def predict_all(self, raw_text: str) -> Dict[str, Any]:
        system_health = self.get_system_status()
        
        if all(m.status == ModelStatus.LOADING for m in self.models):
            return {
                "status": "loading", 
                "message": "System initializing. Please wait..."
            }
            
        clean_text = self.preprocessor.clean(raw_text)

        results = {}
        
        for model in self.models:
            if model.name == 'lstm':
                prediction = model.predict(raw_text)
            else:
                prediction = model.predict(clean_text)
                
            results[model.name] = {
                "label": prediction.label,
                "conf": prediction.confidence
            }
            
            # Inject error info if specific model failed
            if model.status == ModelStatus.FAILED:
                results[model.name]["error"] = "Model Failed"

        return {
            "status": "success",
            "results": results,
            "meta": system_health
        }