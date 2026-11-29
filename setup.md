# Project setup

Run these commands in PowerShell from the project directory.

## Create and activate the virtual environment

```powershell
python -m venv venv

.\venv\Scripts\Activate.ps1

uvicorn app.main:app --reload
```

## Install dependencies

```powershell
pip install fastapi uvicorn openai python-dotenv
pip install langchain langchain-community
pip install langchain-openai
pip install pypdf
pip install psycopg[binary] pgvector
```
