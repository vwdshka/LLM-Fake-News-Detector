from flask import Flask, request, render_template, jsonify
from config import setup_logging
from classifier import ModelOrchestrator

# Setup
setup_logging()
app = Flask(__name__)

orchestrator = ModelOrchestrator()

@app.route('/health', methods=['GET'])
def health_check():
    """API Endpoint to check model status."""
    return jsonify(orchestrator.get_system_status())

@app.route('/', methods=['GET', 'POST'])
def index():
    view_data = {
        "results": None,
        "original_text": "",
        "error_message": None,
        "system_status": None
    }
    
    if request.method == 'POST':
        text = request.form.get('news_text', '')
        view_data["original_text"] = text
        
        if text.strip():
            response = orchestrator.predict_all(text)
            
            if response["status"] == "loading":
                view_data["error_message"] = response["message"]
            else:
                view_data["results"] = response["results"]
                view_data["system_status"] = response["meta"]

    return render_template('index.html', **view_data)

if __name__ == '__main__':
    app.run(debug=True)