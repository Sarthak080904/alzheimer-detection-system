# Alzheimer Detection System

Flask-based web application for Alzheimer detection workflow management using MRI image uploads, patient records, authentication, and deep learning model inference.

## Features

- User registration and login
- Patient record management
- MRI image upload and analysis
- Deep learning based Alzheimer classification
- Result tracking with confidence scores
- Model performance and system information pages

## Tech Stack

- Python
- Flask
- SQLAlchemy
- Flask-Login
- Flask-Migrate
- TensorFlow / Keras
- OpenCV
- PostgreSQL or SQLite

## Project Structure

```text
app/                 Flask app package
templates/           HTML templates
static/              CSS and uploaded files
migrations/          Database migrations
run.py               Application entry point
config.py            Environment-based configuration
oasis_model_predictor.py   Prediction pipeline
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create your environment file from the example:

```bash
copy .env.example .env
```

4. Update `.env` with your values.

5. Run database migrations:

```bash
flask db upgrade
```

6. Start the app:

```bash
python run.py
```

The app runs at `http://127.0.0.1:5000`.

## Environment Variables

```env
SECRET_KEY=replace-with-a-random-secret
DATABASE_URL=sqlite:///instance/database.db
MODEL_PATH=oasis_best_model.keras
FLASK_APP=run.py
FLASK_ENV=development
```

## Notes For GitHub

- Do not commit `.env`, datasets, trained model weights, uploads, or your virtual environment.
- This repository is configured to ignore large local artifacts so it stays shareable for interviews.
- If you want to publish trained models, use Git LFS or provide a download link instead of committing them directly.

## Interview Summary

This project demonstrates:

- Full-stack Flask application development
- Authentication and role-based access
- Database design with relational models
- File upload handling
- ML model integration into a web workflow
- Result presentation for end users

## Future Improvements

- Add automated tests
- Add Docker support
- Add API endpoints for inference
- Add model/version management
- Improve clinical validation and audit logging
