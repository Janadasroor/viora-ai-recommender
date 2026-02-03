#!/bin/bash
cd /home/jnd/python_projects/embedding_sys
source venv/bin/activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
