# Census Income Prediction with FastAPI

**Author:** Jason Mathews

**Course:** WGU D501 Machine Learning DevOps

## Project Repository

https://github.com/jmat398/Deploying-a-Scalable-ML-Pipeline-with-FastAPI

## Project Overview

This project trains a Random Forest classifier to predict
whether annual income exceeds $50,000 and makes predictions
available through a FastAPI REST API.

## Model Performance

| Metric | Test Score |
|---|---:|
| Precision | 0.7932 |
| Recall | 0.5918 |
| F1 score | 0.6779 |

The model was trained on 26,048 records and evaluated on
6,513 held-out records.

## API Endpoints

- GET / : Returns a welcome message.
- POST /data/ : Returns an income classification.
- GET /docs : Provides interactive API documentation.

## Reproduce the Project

Create and activate the environment:

    conda env create -f environment.yml
    conda activate fastapi

Train the model:

    python train_model.py

Run unit tests:

    pytest test_ml.py -v

Check code quality:

    flake8 . --count --max-complexity=10 --max-line-length=127

Start the API:

    uvicorn main:app --host 127.0.0.1 --port 8000

In a separate terminal, test the API:

    python local_api.py

## Validation

- Four unit tests passed locally.
- Flake8 reported zero errors.
- GET and POST requests returned HTTP 200.
- Model card and categorical slice results are included.

## Attribution

Based on the provided Udacity starter repository.
ChatGPT assisted with implementation, troubleshooting,
and documentation. The project was executed and tested locally.

---

## Original Starter Project Instructions

Working in a command line environment is recommended for ease of use with git and dvc. If on Windows, WSL1 or 2 is recommended.

# Environment Set up (pip or conda)
* Option 1: use the supplied file `environment.yml` to create a new environment with conda
* Option 2: use the supplied file `requirements.txt` to create a new environment with pip
    
## Repositories
* Create a directory for the project and initialize git.
    * As you work on the code, continually commit changes. Trained models you want to use in production must be committed to GitHub.
* Connect your local git repo to GitHub.
* Setup GitHub Actions on your repo. You can use one of the pre-made GitHub Actions if at a minimum it runs pytest and flake8 on push and requires both to pass without error.
    * Make sure you set up the GitHub Action to have the same version of Python as you used in development.

# Data
* Download census.csv and commit it to dvc.
* This data is messy, try to open it in pandas and see what you get.
* To clean it, use your favorite text editor to remove all spaces.

# Model
* Using the starter code, write a machine learning model that trains on the clean data and saves the model. Complete any function that has been started.
* Write unit tests for at least 3 functions in the model code.
* Write a function that outputs the performance of the model on slices of the data.
    * Suggestion: for simplicity, the function can just output the performance on slices of just the categorical features.
* Write a model card using the provided template.

# API Creation
*  Create a RESTful API using FastAPI this must implement:
    * GET on the root giving a welcome message.
    * POST that does model inference.
