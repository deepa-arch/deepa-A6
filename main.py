import json
import math
import os
import pandas
from fastapi import FastAPI, HTTPException, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from google.cloud import bigquery
from google.oauth2 import service_account

# --- Natural Language Processing and Environment Imports ---
import nltk
from nltk.stem import PorterStemmer
import google.generativeai as genai
from dotenv import load_dotenv

# --- Load environment variables from .env file ---
load_dotenv()

# --- Configuration ---
KEY_PATH = "D:/practice/service-account.json"
PROJECT_ID = "automated-rune-470206-c6"
DATASET_ID = "patents-public-data.patents.publications"

# --- Authentication & BigQuery Client ---
try:
    credentials = service_account.Credentials.from_service_account_file(KEY_PATH)
    client = bigquery.Client(credentials=credentials, project=PROJECT_ID)
    print("Successfully connected to BigQuery.")
except Exception as e:
    print(f"FATAL: Could not authenticate with BigQuery. Error: {e}")
    exit()

# --- Gemini API Configuration ---
try:
    GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not found in .env file or environment.")
    genai.configure(api_key=GOOGLE_API_KEY)

    # --- THE FIX IS HERE: Use the stable, versioned model name ---
    gemini_model = genai.GenerativeModel('gemini-1.5-pro-latest')
    
    print("Successfully configured Gemini API.")
except Exception as e:
    print(f"FATAL: Could not configure Gemini API. Error: {e}")
    gemini_model = None

# --- Load Synonyms from External File ---
def load_synonyms(filepath: str) -> dict:
    """Loads a synonym map from a JSON file."""
    try:
        with open(filepath, 'r') as f: return json.load(f)
    except: return {}
SYNONYM_MAP = load_synonyms("synonyms.json")


# --- FastAPI Application ---
app = FastAPI(
    title="Intelligent Patent Search API",
    description="An API to search patents and interact with a Gemini-powered chatbot.",
    version="2.0.0",
)

# --- CORS Middleware ---
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


# --- Search Endpoint (Unchanged) ---
@app.get("/search", tags=["Patents"])
async def search_patents(query: str = Query(..., min_length=3), limit: int = Query(25, gt=0, le=100), page: int = Query(1, gt=0), sort: str = Query("date_desc")):
    # ... (This entire function is correct from the previous step, no changes needed)
    print(f"Intelligent search for query='{query}'...")
    stemmer = PorterStemmer()
    search_words = query.lower().split()
    per_word_clauses = []
    for word in search_words:
        expanded_terms = {word, stemmer.stem(word)}
        if word in SYNONYM_MAP:
            expanded_terms.update(SYNONYM_MAP[word])
        term_or_clauses = [f"LOWER(text) LIKE '%{term}%'" for term in expanded_terms]
        word_clause_group = " OR ".join(term_or_clauses)
        full_word_clause = f"""
        (
            EXISTS(SELECT 1 FROM UNNEST(title_localized) WHERE language = 'en' AND ({word_clause_group})) OR
            EXISTS(SELECT 1 FROM UNNEST(abstract_localized) WHERE language = 'en' AND ({word_clause_group})) OR
            EXISTS(SELECT 1 FROM UNNEST(claims_localized) WHERE language = 'en' AND ({word_clause_group})) OR
            EXISTS(SELECT 1 FROM UNNEST(description_localized) WHERE language = 'en' AND ({word_clause_group}))
        )
        """
        per_word_clauses.append(full_word_clause)
    where_clause = "WHERE " + " AND ".join(per_word_clauses)
    sort_options = {"date_desc": "publication_date DESC", "date_asc": "publication_date ASC", "title_asc": "title ASC"}
    order_by_clause = sort_options.get(sort, "publication_date DESC")
    offset = (page - 1) * limit
    count_sql = f"SELECT COUNT(*) as total_results FROM `{DATASET_ID}` {where_clause}"
    data_sql = f"""
        SELECT
            publication_number,
            (SELECT text FROM UNNEST(title_localized) WHERE language = 'en' LIMIT 1) as title,
            (SELECT text FROM UNNEST(abstract_localized) WHERE language = 'en' LIMIT 1) as abstract,
            (SELECT ARRAY_AGG(h.name) FROM UNNEST(assignee_harmonized) h) as assignees,
            CASE WHEN publication_date > 0 THEN PARSE_DATE('%Y%m%d', CAST(publication_date AS STRING)) ELSE NULL END as publication_date,
            CASE
                WHEN COALESCE(priority_date, filing_date) > 0
                THEN DATE_ADD(PARSE_DATE('%Y%m%d', CAST(COALESCE(priority_date, filing_date) AS STRING)), INTERVAL 20 YEAR)
                ELSE NULL
            END as expiry_date
        FROM `{DATASET_ID}`
        {where_clause}
        ORDER BY {order_by_clause}
        LIMIT @limit OFFSET @offset
    """
    job_config = bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("limit", "INT64", limit), bigquery.ScalarQueryParameter("offset", "INT64", offset)])
    try:
        count_job = client.query(count_sql, job_config=job_config, timeout=180)
        total_results = list(count_job.result())[0]['total_results']
        if total_results == 0:
             return {"patents": [], "page": page, "limit": limit, "total_results": 0, "total_pages": 0}
        data_job = client.query(data_sql, job_config=job_config, timeout=180)
        df = data_job.result().to_dataframe()
        json_string = df.to_json(orient="records", date_format="iso", default_handler=str)
        patents = json.loads(json_string)
        return {"total_results": total_results, "page": page, "limit": limit, "total_pages": math.ceil(total_results / limit), "patents": patents}
    except Exception as e:
        print(f"An error occurred during search: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")


# --- Patent Detail Endpoint (Unchanged) ---
@app.get("/patent/{publication_number}", tags=["Patents"])
async def get_patent_details(publication_number: str):
    # ... (This entire function is correct, no changes needed)
    print(f"Fetching details for patent: {publication_number}...")
    sql_query = f"""
        SELECT
            publication_number, family_id,
            CASE WHEN priority_date > 0 THEN PARSE_DATE('%Y%m%d', CAST(priority_date AS STRING)) ELSE NULL END as priority_date,
            CASE WHEN filing_date > 0 THEN PARSE_DATE('%Y%m%d', CAST(filing_date AS STRING)) ELSE NULL END as filing_date,
            CASE WHEN publication_date > 0 THEN PARSE_DATE('%Y%m%d', CAST(publication_date AS STRING)) ELSE NULL END as publication_date,
            CASE WHEN grant_date > 0 THEN PARSE_DATE('%Y%m%d', CAST(grant_date AS STRING)) ELSE NULL END as grant_date,
            CASE
                WHEN COALESCE(priority_date, filing_date) > 0
                THEN DATE_ADD(PARSE_DATE('%Y%m%d', CAST(COALESCE(priority_date, filing_date) AS STRING)), INTERVAL 20 YEAR)
                ELSE NULL
            END as expiry_date,
            (SELECT text FROM UNNEST(title_localized) WHERE language = 'en' LIMIT 1) as title,
            (SELECT text FROM UNNEST(abstract_localized) WHERE language = 'en' LIMIT 1) as abstract,
            (SELECT text FROM UNNEST(description_localized) WHERE language = 'en' LIMIT 1) as description,
            (SELECT text FROM UNNEST(claims_localized) WHERE language = 'en' LIMIT 1) as claims,
            (SELECT ARRAY_AGG(h.name) FROM UNNEST(inventor_harmonized) h) as inventors,
            (SELECT ARRAY_AGG(h.name) FROM UNNEST(assignee_harmonized) h) as assignees,
            (SELECT ARRAY_AGG(i.code) FROM UNNEST(ipc) i) as ipc_codes
        FROM `{DATASET_ID}`
        WHERE publication_number = @pub_num
        LIMIT 1
    """
    job_config = bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("pub_num", "STRING", publication_number)])
    try:
        query_job = client.query(sql_query, job_config=job_config)
        df = query_job.result().to_dataframe()
        if df.empty:
            raise HTTPException(status_code=404, detail="Patent not found.")
        json_string = df.to_json(orient="records", date_format="iso", default_handler=str)
        return json.loads(json_string)[0]
    except Exception as e:
        print(f"An error occurred while fetching patent details: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")


# ... (all other code in main.py remains the same)

# ... (all other code in main.py remains the same)

# ----------------- RAG Chatbot Endpoint (Corrected and Final) -----------------
@app.post("/chat", tags=["Chatbot"])
async def chat_with_patents(
    question: str = Body(..., embed=True),
    patent_id: str = Body(None, embed=True),
    patent_ids: list[str] = Body(None, embed=True)
):
    """Handles chatbot questions based on the context of one or more patents."""
    if not gemini_model:
        raise HTTPException(status_code=503, detail="Gemini API is not configured or available on the server.")

    prompt = ""

    # --- Detail Page Mode ---
    if patent_id:
        print(f"Chatbot request for single patent: {patent_id}")
        sql = f"""
            SELECT
                publication_number,
                (SELECT ARRAY_AGG(h.name) FROM UNNEST(assignee_harmonized) h) as assignees,
                (SELECT ARRAY_AGG(h.name) FROM UNNEST(inventor_harmonized) h) as inventors,
                (SELECT text FROM UNNEST(title_localized) WHERE language = 'en' LIMIT 1) as title,
                (SELECT text FROM UNNEST(abstract_localized) WHERE language = 'en' LIMIT 1) as abstract,
                (SELECT text FROM UNNEST(claims_localized) WHERE language = 'en' LIMIT 1) as claims,
                (SELECT text FROM UNNEST(description_localized) WHERE language = 'en' LIMIT 1) as description
            FROM `{DATASET_ID}` WHERE publication_number = @pub_num LIMIT 1
        """
        job_config = bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("pub_num", "STRING", patent_id)])
        
        try:
            df = client.query(sql, job_config=job_config).result().to_dataframe()
            if df.empty: raise HTTPException(status_code=404, detail="Patent context not found.")
            
            p = df.to_dict(orient='records')[0]

            # --- THE DEFINITIVE FIX IS HERE: A verbose but completely safe way to handle arrays ---

            # Process Assignees safely
            assignees_list = p.get('assignees')
            if assignees_list is not None and len(assignees_list) > 0:
                # Filter out any potential None values inside the list before joining
                assignees_text = ', '.join(str(item) for item in assignees_list if item is not None)
                # If the list only contained None, the string will be empty. Default to "N/A".
                if not assignees_text:
                    assignees_text = "N/A"
            else:
                assignees_text = "N/A"

            # Process Inventors safely
            inventors_list = p.get('inventors')
            if inventors_list is not None and len(inventors_list) > 0:
                inventors_text = ', '.join(str(item) for item in inventors_list if item is not None)
                if not inventors_text:
                    inventors_text = "N/A"
            else:
                inventors_text = "N/A"
            
            description_text = (p.get('description') or 'N/A')[:15000]

            context = f"""
                Publication Number: {p.get('publication_number') or 'N/A'}
                Assignees: {assignees_text}
                Inventors: {inventors_text}
                Title: {p.get('title') or 'N/A'}
                Abstract: {p.get('abstract') or 'N/A'}
                Claims: {p.get('claims') or 'N/A'}
                Description: {description_text}
            """
            
            prompt = f"""You are a helpful patent analysis assistant. Answer questions based ONLY on the patent text provided. Do not use outside knowledge. If the answer isn't in the text, state: 'This information is not available in the provided patent document.'
            
            Patent Text:
            ---
            {context}
            ---
            
            Question: {question}"""

        except Exception as e:
            print(f"Error during context preparation: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to fetch patent context: {e}")

    # --- List Page Mode (Unchanged) ---
    elif patent_ids:
        # ... (This part of the function is correct and does not need to be changed)
        print(f"Chatbot request for list of {len(patent_ids)} patents.")
        sql = f"""
            SELECT publication_number,
                (SELECT text FROM UNNEST(title_localized) WHERE language = 'en' LIMIT 1) as title,
                (SELECT text FROM UNNEST(abstract_localized) WHERE language = 'en' LIMIT 1) as abstract
            FROM `{DATASET_ID}` WHERE publication_number IN UNNEST(@pub_nums)
        """
        job_config = bigquery.QueryJobConfig(query_parameters=[bigquery.ArrayQueryParameter("pub_nums", "STRING", patent_ids)])
        try:
            df = client.query(sql, job_config=job_config).result().to_dataframe()
            summaries = [f"Patent {r['publication_number']}:\nTitle: {r['title'] or 'N/A'}\nAbstract: {r['abstract'] or 'N/A'}" for r in df.to_dict(orient='records')]
            context = "\n---\n".join(summaries)
            prompt = f"""You are a helpful patent analysis assistant. Answer questions based ONLY on the patent summaries provided. Start your response with 'Based on the patents currently on this page...'. If the answer isn't in the text, state: 'This information is not available in the provided patent summaries.'
            
            Patent Summaries:
            ---
            {context}
            ---
            
            Question: {question}"""

        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to fetch patent list context: {e}")

    else:
        raise HTTPException(status_code=400, detail="No context provided. Please supply either a patent_id or patent_ids.")

    # --- Call the Gemini API (Unchanged) ---
    try:
        response = gemini_model.generate_content(prompt)
        return {"answer": response.text}
    except Exception as e:
        print(f"Gemini API call failed: {e}")
        raise HTTPException(status_code=500, detail="The AI model could not process the request.")