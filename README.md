# Unified Prompt-Driven Image Generation and Web-Scale Image Aggregation System

A web-based image intelligence application that processes a user-provided prompt and presents image results through a unified interface. The project combines AI-assisted image generation with image aggregation/retrieval to help users explore generated and real-world visual content from one prompt.

## Features

- Text-prompt-driven image workflow
- Web-based user interface
- AI/model integration for image processing
- Image upload support
- Generated-image gallery
- Metadata-backed gallery
- Responsive frontend using HTML, CSS, and JavaScript
- Python backend
- Model management through a dedicated module

## Project Structure

```text
unified-prompt-driven-image-generation/
├── app.py
├── models_manager.py
├── init_dataset.py
├── requirements.txt
├── yolov8n.pt
├── templates/
│   └── index.html
└── static/
    ├── css/
    │   └── style.css
    ├── js/
    │   └── script.js
    ├── generated/
    │   └── .gitkeep
    ├── gallery/
    ├── uploads/
    │   └── .gitkeep
    └── gallery_metadata.json
```

## Tech Stack

- **Backend:** Python
- **Web framework:** Flask
- **Frontend:** HTML5, CSS3, JavaScript
- **AI / Computer Vision:** YOLO-based model integration
- **Model file:** YOLOv8 Nano (`yolov8n.pt`)
- **Data / Metadata:** JSON
- **Version control:** Git and GitHub

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/unified-prompt-driven-image-generation.git
cd unified-prompt-driven-image-generation
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

Then open the local address shown by Flask in your browser.

## Notes

- Runtime-generated images are intentionally excluded from version control.
- Uploaded images are intentionally excluded from version control.
- Do not commit API keys, passwords, tokens, or other secrets.
- If the application requires a model file that is not included in a deployment environment, place the required model in the expected project location or update the model-loading configuration.

## Key Outcome

The project provides a unified interface for prompt-driven image workflows, bringing model-based visual processing and image aggregation into a single web application.

## Future Enhancements

- Integrate additional image-search providers
- Add richer prompt controls
- Add image ranking and relevance scoring
- Add user authentication and personalized galleries
- Deploy the application using a cloud platform
- Add automated testing and CI/CD
- Improve model loading and inference performance

## Author

**Sravya**

> Academic / portfolio project — Unified Prompt-Driven Image Generation and Web-Scale Image Aggregation System.
