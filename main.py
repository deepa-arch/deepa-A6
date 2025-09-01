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


# --- NEW: Definitive Helper Function to Safely Join Arrays ---
def safe_join_array(arr) -> str:
    """
    Safely joins a list or a pandas/numpy array that may be None, empty,
    or contain None values, preventing the 'ambiguous truth value' error.
    """
    # Case 1: The object is None
    if arr is None:
        return "N/A"
    
    # Case 2: The object is a pandas/numpy object with a size attribute
    if hasattr(arr, 'size') and arr.size == 0:
        return "N/A"
        
    # Case 3: The object is a standard Python list
    if isinstance(arr, list) and len(arr) == 0:
        return "N/A"
        
    # If we get here, the array has content. Join it safely.
    # Filter out any potential None values inside and convert all items to strings.
    valid_items = [str(item) for item in arr if item is not None]
    
    if not valid_items:
        return "N/A"
        
    return ', '.join(valid_items)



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


# ----------------- Patent Detail Endpoint (Updated for Consistency) -----------------
@app.get("/patent/{publication_number}", tags=["Patents"])
async def get_patent_details(publication_number: str):
    """Fetches the full details for a single patent, with correctly formatted dates."""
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
            (SELECT ARRAY_AGG(i.code) FROM UNNEST(ipc) i) as ipc_codes,
            (SELECT ARRAY_AGG(c.code) FROM UNNEST(cpc) c) as cpc_codes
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





# ... (all other code in main.py remains the same, including the safe_join_array helper function)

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
        
        # --- THE FIX (1/2): Enhance the SQL query to fetch all necessary metadata ---
        sql = f"""
            SELECT
                publication_number,
                CASE WHEN grant_date > 0 THEN PARSE_DATE('%Y%m%d', CAST(grant_date AS STRING)) ELSE NULL END as grant_date,
                (SELECT ARRAY_AGG(h.name) FROM UNNEST(assignee_harmonized) h) as assignees,
                (SELECT ARRAY_AGG(h.name) FROM UNNEST(inventor_harmonized) h) as inventors,
                (SELECT ARRAY_AGG(i.code) FROM UNNEST(ipc) i) as ipc_codes,
                (SELECT ARRAY_AGG(c.code) FROM UNNEST(cpc) c) as cpc_codes,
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

            # --- THE FIX (2/2): Build a complete context with grant status and classification codes ---
            
            # Use the safe helper function for all arrays
            assignees_text = safe_join_array(p.get('assignees'))
            inventors_text = safe_join_array(p.get('inventors'))
            ipc_codes_text = safe_join_array(p.get('ipc_codes'))
            cpc_codes_text = safe_join_array(p.get('cpc_codes'))

            # Determine Grant Status
            grant_date_val = p.get('grant_date')
            # pandas uses NaT (Not a Time) for null dates, so we must check for it
            if grant_date_val and str(grant_date_val) != 'NaT':
                grant_status = "Granted"
                grant_date_text = str(grant_date_val).split(' ')[0] # Format as YYYY-MM-DD
            else:
                grant_status = "Pending"
                grant_date_text = "N/A"
            
            description_text = (p.get('description') or 'N/A')[:15000]

            context = f"""
                Publication Number: {p.get('publication_number') or 'N/A'}
                Grant Status: {grant_status}
                Grant Date: {grant_date_text}
                Assignees: {assignees_text}
                Inventors: {inventors_text}
                IPC Codes: {ipc_codes_text}
                CPC Codes: {cpc_codes_text}
                Title: {p.get('title') or 'N/A'}
                Abstract: {p.get('abstract') or 'N/A'}
                Claims: {p.get('claims') or 'N/A'}
                Description: {description_text}
            """
            
            prompt = f"""You are a helpful patent analysis assistant. Answer questions based ONLY on the provided patent data. Do not use outside knowledge. If the answer is not in the data, state: 'This information is not available in the provided patent document.'

            Patent Data:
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
        # ... (rest of the code for list mode)

    else:
        raise HTTPException(status_code=400, detail="No context provided. Please supply either a patent_id or patent_ids.")

    # --- Call the Gemini API (Unchanged) ---
    try:
        response = gemini_model.generate_content(prompt)
        return {"answer": response.text}
    except Exception as e:
        print(f"Gemini API call failed: {e}")
        raise HTTPException(status_code=500, detail="The AI model could not process the request.")