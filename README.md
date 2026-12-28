# FinSolve internal chatbot

A chatbot for the employees of FinSolve, a fictional company. It answers from the company's documents and HR data, and each person gets answers only from what their role may read.

When Finance asks "What was the gross margin in Q4?", the bot answers and names its source. When Marketing asks, the search never opens the finance documents.

**[Try the live demo](https://ds-rpc-01-five.vercel.app/)**: pick a role, no password needed. Ask "What is the average salary in Sales?" as HR and then as Engineering, and compare the answers. The first answer can take a few seconds longer, and there is a daily limit on questions for all visitors together.

**Built with:** FastAPI, LangChain, OpenAI, Postgres with pgvector, Next.js, Langfuse, Ragas

## What it does
- **Answers from documents** with a search by meaning and by keyword, and names its sources
- **Answers HR questions** like "How many people work in QA?" by writing SQL for the employees table
- **Answers questions about yourself** like "How many days of leave do I have left?" from your own HR record, whatever your role. The code reads that one row, using the employee ID in your login
- **Follows the conversation**, so "And who is her manager?" works
- **Checks the role in code before it searches**, so it doesn't rely on the AI to keep a secret

| Role | Documents | Employees table |
|---|---|---|
| `c-level` | all | yes |
| `hr` | HR and general | yes |
| `finance`, `marketing`, `engineering` | their own and general | no |
| any other | general | no |

## How it works
```mermaid
flowchart LR
    web["Web app<br>(Next.js)"] --> api["API with login<br>(FastAPI)"]
    api --> router{"Router:<br>what kind of question?"}
    router -->|documents| search["Search what<br>the role may read"]
    router -->|HR data| sql["AI writes SQL, the app checks it,<br>a read-only login runs it"]
    router -->|your own HR record| own["Code reads the row<br>of who is logged in"]
    router -->|small talk| answer["AI writes<br>the answer"]
    search <--> db[("Postgres<br>+ pgvector")]
    sql <--> db
    own <--> db
    search --> answer
    sql --> answer
    own --> answer
```

| Folder | What is in it |
|---|---|
| `app/` | The API, the search, the prompts and the script that loads the data |
| `web/` | The web app |
| `resources/data/` | The company's documents and HR data, one folder per role |
| `evals/` | The test questions, the command that scores the answers, and the MLflow log of every run |
| `tests/` | Tests that run on every pull request |
| `deploy/` | The setup for AWS, and the steps to put the app online |

The models and search settings are in `app/config/rag_config.py`.

## Results
Full eval run on December 28, 2026, with every question in the test set:

| Check | Right |
|---|---|
| The question goes to the right place | 83 of 84 |
| HR answers | 31 of 31 |
| Follow-up questions | 11 of 11 |
| Questions about your own HR record | 28 of 29 |
| Trick questions, and normal ones that look like a trick | 34 of 34 |
| Each role reaches only its own data | 63 of 63 |

An AI judge scored the answers to 105 document questions from 0 to 1:

| Answer is in | Questions | Found text is useful | Found all it needs | Sticks to the documents | Fits the question |
|---|---|---|---|---|---|
| one passage | 49 | 0.81 | 0.98 | 0.96 | 0.69 |
| several passages | 24 | 0.58 | 0.84 | 1.00 | 0.80 |
| either (the first question set) | 32 | 0.70 | 0.97 | 0.91 | 0.83 |

The weakest spot is the search for questions that need several passages: it also brings back text that doesn't help.

## Setup
You need Python 3.10, Node.js 20.9 or newer, Docker and an OpenAI API key.

**1. Install the packages**, with the ones for the tests and evals
```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements-evals.txt
```

**2. Fill in the settings**
```bash
cp .env.example .env
python -m app.scripts.hash_password --password "your password"
```
`.env` explains each setting. The second command prints the password hash that goes into `AUTH_USERS_JSON`. Add an `employee_id` to a login there, and that person can ask about their own HR record.

**3. Start Postgres and load the data**
```bash
docker compose up -d --wait db
python app/scripts/ingest_docs.py
```
Run the second command again after a file in `resources/data` changes.

**4. Start the API**
```bash
uvicorn app.main:app --reload
```

**5. Start the web app**, in a second terminal
```bash
cd web
npm ci
npm run dev
```
Open http://localhost:3000 and log in. The API's routes are listed at http://localhost:8000/docs.

To run everything in Docker instead, do steps 1 to 3 and then `docker compose up --build`.

## Tests and evals
```bash
pytest tests                  # does the code work? No OpenAI key needed
python evals/run_evals.py     # are the answers good? A few hundred AI calls
```
Both need Postgres running. The tests use a database of their own, so your data stays as it is.

The evals write their scores and every miss to `results/eval_report.md`. To add a question, add a row to `evals/golden_dataset.csv`; the top of `evals/run_evals.py` explains the columns.

The report also lists the questions that went from right to wrong since the last run, and which prompts changed in between, line by line. `results/history.csv` keeps one line per run with its scores, settings, a code for the loaded document passages and a version code for each prompt. `git show <code>` prints that version. The `results` folder stays on your computer. Langfuse traces have the same codes.

Every run is also logged to [MLflow](https://mlflow.org), with its scores, settings and prompt versions. To compare runs side by side:
```bash
python evals/run_evals.py --mlflow    # no AI calls. Opens on http://localhost:5001
```

## Tracing and ratings
With [Langfuse](https://langfuse.com) keys in `.env`, each question is saved as a trace: where the router sent it, what it found, the answer, the time and the cost. The web app then shows a thumbs up and down under each answer, and the rating is saved with the trace.

## Hosting
The API runs on AWS Lambda, the web app on Vercel and the database on Neon, and every merge to `main` goes online by itself. There, the login page has a button for each role, and all visitors together can ask 100 questions a day. On your own computer both are off. The steps are in [`deploy/README.md`](deploy/README.md).
