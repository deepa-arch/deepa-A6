import json
import math
import pandas
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from google.cloud import bigquery
from google.oauth2 import service_account

# --- NEW: Import NLTK for stemming ---
import nltk
from nltk.stem import PorterStemmer

# --- Configuration (remains the same) ---
KEY_PATH = "D:/practice/service-account.json"
PROJECT_ID = "automated-rune-470206-c6"
DATASET_ID = "patents-public-data.patents.publications"

# --- Authentication & BigQuery Client (remains the same) ---
try:
    credentials = service_account.Credentials.from_service_account_file(KEY_PATH)
    client = bigquery.Client(credentials=credentials, project=PROJECT_ID)
    print("Successfully connected to BigQuery.")
except Exception as e:
    print(f"FATAL: Could not authenticate with BigQuery. Error: {e}")
    exit()

# --- FastAPI Application (remains the same) ---
app = FastAPI(
    title="Patent Data API",
    description="An API to search and retrieve patent data from Google BigQuery.",
    version="1.0.0",
)

# --- CORS Middleware (remains the same) ---
origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- UPGRADED Search Endpoint with Stemming and Synonyms ---
@app.get("/search", tags=["Patents"])
async def search_patents(
    query: str = Query(..., min_length=3, description="Search term for patents."),
    limit: int = Query(25, gt=0, le=100, description="Results per page."),
    page: int = Query(1, gt=0, description="Page number."),
    sort: str = Query("date_desc", description="Sort order: 'date_desc', 'date_asc', 'title_asc'"),
):
    """
    Searches patents using keyword matching with stemming and synonyms.
    """
    print(f"Intelligent search for query='{query}', limit={limit}, page={page}, sort='{sort}'...")

    # --- NEW: Keyword Expansion Logic ---
    stemmer = PorterStemmer()    
    
    # You can expand this map with any domain-specific synonyms you need.
    SYNONYM_MAP = {
        # "resonator": ["optical cavity"],
        # "panel": ["array", "module"],
        # "solar": ["photovoltaic"]
    }

    search_words = query.lower().split()
    
    # This list will hold the large (OR-grouped) condition blocks for each word.
    per_word_clauses = []

    for word in search_words:
        # 1. Get all variations for the word
        expanded_terms = set()
        expanded_terms.add(word)
        expanded_terms.add(stemmer.stem(word)) # Add the stemmed version
        if word in SYNONYM_MAP:
            expanded_terms.update(SYNONYM_MAP[word]) # Add all synonyms

        # 2. Build the inner OR clause for this word's variations
        term_or_clauses = [f"LOWER(text) LIKE '%{term}%'" for term in expanded_terms]
        
        # This creates a block like: (LIKE '%resonator%' OR LIKE '%reson%' OR LIKE '%optical cavity%')
        word_clause_group = " OR ".join(term_or_clauses)

        # 3. Build the final EXISTS clause for this entire group
        full_word_clause = f"""
        (
            EXISTS(SELECT 1 FROM UNNEST(title_localized) WHERE language = 'en' AND ({word_clause_group})) OR
            EXISTS(SELECT 1 FROM UNNEST(abstract_localized) WHERE language = 'en' AND ({word_clause_group})) OR
            EXISTS(SELECT 1 FROM UNNEST(claims_localized) WHERE language = 'en' AND ({word_clause_group})) OR
            EXISTS(SELECT 1 FROM UNNEST(description_localized) WHERE language = 'en' AND ({word_clause_group}))
        )
        """
        per_word_clauses.append(full_word_clause)

    # The final WHERE clause joins each word's block with AND
    where_clause = "WHERE " + " AND ".join(per_word_clauses)
    
    # --- Sorting and Pagination (unchanged) ---
    sort_options = {
        "date_desc": "publication_date DESC",
        "date_asc": "publication_date ASC",
        "title_asc": "title ASC",
    }
    order_by_clause = sort_options.get(sort, "publication_date DESC")
    offset = (page - 1) * limit

    # --- SQL Queries (now using the much more complex `where_clause`) ---
    count_sql = f"""
        SELECT COUNT(*) as total_results
        FROM `{DATASET_ID}`
        {where_clause}
    """
    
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
        FROM
            `{DATASET_ID}`
        {where_clause}
        ORDER BY
            {order_by_clause}
        LIMIT @limit
        OFFSET @offset
    """
    
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("limit", "INT64", limit),
            bigquery.ScalarQueryParameter("offset", "INT64", offset),
        ]
    )

    try:
        print("Running intelligent count query...")
        count_job = client.query(count_sql, job_config=job_config, timeout=180) # Increased timeout
        total_results = list(count_job.result())[0]['total_results']
        
        if total_results == 0:
             return { "patents": [], "page": page, "limit": limit, "total_results": 0, "total_pages": 0 }

        print("Running intelligent data query...")
        data_job = client.query(data_sql, job_config=job_config, timeout=180) # Increased timeout
        df = data_job.result().to_dataframe()

        json_string = df.to_json(orient="records", date_format="iso", default_handler=str)
        patents = json.loads(json_string)

        return {
            "total_results": total_results,
            "page": page,
            "limit": limit,
            "total_pages": math.ceil(total_results / limit),
            "patents": patents
        }

    except Exception as e:
        print(f"An error occurred during search: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")


# --- Detail Endpoint (remains unchanged) ---
@app.get("/patent/{publication_number}", tags=["Patents"])
async def get_patent_details(publication_number: str):
    # ... (This function does not need to be changed)
    # The previous robust version is correct.
    print(f"Fetching details for patent: {publication_number}...")
    sql_query = f"""
        SELECT
            publication_number,
            family_id,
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
        results = query_job.result()
        df = results.to_dataframe()
        if df.empty:
            raise HTTPException(status_code=404, detail="Patent not found.")
        json_string = df.to_json(orient="records", date_format="iso", default_handler=str)
        return json.loads(json_string)[0]
    except Exception as e:
        print(f"An error occurred while fetching patent details: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")