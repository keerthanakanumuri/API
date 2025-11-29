# Mini AI Interview Screener (Backend Only)

## How to Run
1. Clone repo
2. Create a virtual environment:
   python -m venv venv
3. Activate it:
   venv\Scripts\Activate.ps1   (Windows)
4. Install packages:
   pip install -r requirements.txt
5. Set environment variable:
   $env:LLM_PROVIDER="heuristic"
   or add OPENAI_API_KEY for OpenAI mode.
6. Start server:
   uvicorn main:app --reload --port 8080

## Endpoints
- POST /evaluate-answer
- POST /rank-candidates

## Tech Stack
- Python
- FastAPI
- Uvicorn
- (Optional) OpenAI API
