import json
import math
import os
import pandas
from datetime import date
from nltk.stem import PorterStemmer

# --- FastAPI and Database Imports ---
from fastapi import FastAPI, HTTPException, Query, Body, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, Integer, String, Date, ARRAY
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.dialects.postgresql import insert as pg_insert

# --- BigQuery and Google Service Imports ---
from google.cloud import bigquery
from google.oauth2 import service_account

# --- Natural Language Processing and Environment Imports ---
import google.generativeai as genai
from dotenv import load_dotenv

# --- Load environment variables from .env file ---
load_dotenv()

# ==============================================================================
# 1. APPLICATION CONFIGURATION
# ==============================================================================
KEY_PATH = "D:/practice/service-account.json"
PROJECT_ID = "automated-rune-470206-c6"
DATASET_ID = "patents-public-data.patents.publications"
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in .env file or environment.")

# ==============================================================================
# 2. DATABASE SETUP
# ==============================================================================
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Patent(Base):
    __tablename__ = 'patents'
    id = Column(Integer, primary_key=True, index=True)
    publication_number = Column(String, unique=True, index=True, nullable=False)
    family_id = Column(String)
    title = Column(String, index=True)
    abstract = Column(String)
    description = Column(String)
    claims = Column(String)
    assignees = Column(ARRAY(String))
    inventors = Column(ARRAY(String))
    ipc_codes = Column(ARRAY(String))
    cpc_codes = Column(ARRAY(String))
    publication_date = Column(Date)
    priority_date = Column(Date)
    filing_date = Column(Date)
    grant_date = Column(Date)
    expiry_date = Column(Date)

class SearchCache(Base):
    __tablename__ = 'search_cache'
    id = Column(Integer, primary_key=True, index=True)
    query_key = Column(String, unique=True, index=True, nullable=False)
    total_results = Column(Integer)
    total_pages = Column(Integer)
    publication_numbers = Column(ARRAY(String))
    created_at = Column(Date, default=date.today)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ==============================================================================
# 3. EXTERNAL SERVICE CLIENTS
# ==============================================================================
try:
    credentials = service_account.Credentials.from_service_account_file(KEY_PATH)
    bq_client = bigquery.Client(credentials=credentials, project=PROJECT_ID)
    print("Successfully connected to BigQuery.")
except Exception as e:
    print(f"FATAL: Could not authenticate with BigQuery. Error: {e}")
    exit()

try:
    GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not found in .env file or environment.")
    genai.configure(api_key=GOOGLE_API_KEY)
    # Using a valid, stable model name
    gemini_model = genai.GenerativeModel('gemini-1.5-pro-latest')
    print("Successfully configured Gemini API.")
except Exception as e:
    print(f"FATAL: Could not configure Gemini API. Error: {e}")
    gemini_model = None

# ==============================================================================
# 4. FASTAPI APPLICATION & ENDPOINTS
# ==============================================================================
app = FastAPI(
    title="Intelligent Patent Search API",
    description="An API to search patents and interact with a Gemini-powered chatbot, with a PostgreSQL caching layer.",
    version="5.2.0", # Version increment for the fix
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.on_event("startup")
def on_startup():
    print("Application startup: Creating database tables if they don't exist...")
    Base.metadata.create_all(bind=engine)
    print("Database tables are ready.")

# --- Search Endpoint (Corrected with Optional Date Filter) ---
@app.get("/search", tags=["Patents"])
async def search_patents(
    query: str = Query(..., min_length=3),
    limit: int = Query(25, gt=0, le=100),
    page: int = Query(1, gt=0),
    sort: str = Query("date_desc"),
    filing_date_after: str = Query(None, description="Filter for patents filed after this date. Format: YYYY-MM-DD", regex=r"^\d{4}-\d{2}-\d{2}$"),
    db: Session = Depends(get_db)
):
    # The cache key correctly uses the optional parameter from the URL.
    query_key = f"q={query}|l={limit}|p={page}|s={sort}|fda={filing_date_after}"
    
    cached_search = db.query(SearchCache).filter(SearchCache.query_key == query_key).first()
    if cached_search:
        print(f"SEARCH CACHE HIT for key: {query_key}")
        if not cached_search.publication_numbers:
            return {"patents": [], "page": page, "limit": limit, "total_results": 0, "total_pages": 0}
        
        patents_map = {p.publication_number: p for p in db.query(Patent).filter(Patent.publication_number.in_(cached_search.publication_numbers)).all()}
        ordered_patents = [patents_map[pub_num] for pub_num in cached_search.publication_numbers if pub_num in patents_map]
        
        return {
            "total_results": cached_search.total_results,
            "page": page,
            "limit": limit,
            "total_pages": cached_search.total_pages,
            "patents": ordered_patents
        }

    print(f"SEARCH CACHE MISS for key: {query_key}. Querying BigQuery...")
    stemmer = PorterStemmer()
    search_words = query.lower().split()
    per_word_clauses = [f"(EXISTS(SELECT 1 FROM UNNEST(title_localized) WHERE language = 'en' AND (LOWER(text) LIKE '%{word}%' OR LOWER(text) LIKE '%{stemmer.stem(word)}%')) OR EXISTS(SELECT 1 FROM UNNEST(abstract_localized) WHERE language = 'en' AND (LOWER(text) LIKE '%{word}%' OR LOWER(text) LIKE '%{stemmer.stem(word)}%')))" for word in search_words]
    
    where_clause = "WHERE " + " AND ".join(per_word_clauses)

    # --- THIS IS THE CORRECTED LOGIC ---
    # Only add the date filter if the parameter is actually provided in the URL.
    if filing_date_after:
        filing_date_int = int(filing_date_after.replace('-', ''))
        where_clause += f" AND filing_date > {filing_date_int}"
        print(f"Applying optional date filter: filing_date > {filing_date_int}")
    
    # The hardcoded line has been removed.

    sort_options = {"date_desc": "publication_date DESC", "date_asc": "publication_date ASC", "title_asc": "(SELECT text FROM UNNEST(title_localized) WHERE language = 'en' LIMIT 1) ASC"}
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
            CASE WHEN COALESCE(priority_date, filing_date) > 0 THEN DATE_ADD(PARSE_DATE('%Y%m%d', CAST(COALESCE(priority_date, filing_date) AS STRING)), INTERVAL 20 YEAR) ELSE NULL END as expiry_date
        FROM `{DATASET_ID}` {where_clause} ORDER BY {order_by_clause} LIMIT @limit OFFSET @offset
    """
    job_config = bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("limit", "INT64", limit), bigquery.ScalarQueryParameter("offset", "INT64", offset)])
    try:
        total_results = list(bq_client.query(count_sql, job_config=job_config).result())[0]['total_results']
        if total_results == 0:
             return {"patents": [], "page": page, "limit": limit, "total_results": 0, "total_pages": 0}
        
        df = bq_client.query(data_sql, job_config=job_config).result().to_dataframe()
        patents_list = json.loads(df.to_json(orient="records", date_format="iso", default_handler=str))
        pub_numbers = [p['publication_number'] for p in patents_list]
        total_pages = math.ceil(total_results / limit)
        
        db.add(SearchCache(query_key=query_key, total_results=total_results, total_pages=total_pages, publication_numbers=pub_numbers))
        
        existing_patents = {p[0] for p in db.query(Patent.publication_number).filter(Patent.publication_number.in_(pub_numbers)).all()}
        new_patents_to_add = [Patent(**p) for p in patents_list if p['publication_number'] not in existing_patents]
        if new_patents_to_add:
            db.add_all(new_patents_to_add)

        db.commit()
        return {"total_results": total_results, "page": page, "limit": limit, "total_pages": total_pages, "patents": patents_list}
    except Exception as e:
        db.rollback()
        print(f"An error occurred during BigQuery search: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")

# --- (The rest of the file, /patent/{publication_number} and /chat, is unchanged) ---
# ...
@app.get("/patent/{publication_number}", tags=["Patents"])
async def get_patent_details(publication_number: str, db: Session = Depends(get_db)):
    cached_patent = db.query(Patent).filter(Patent.publication_number == publication_number).first()
    if cached_patent and cached_patent.description:
        print(f"CACHE HIT (full details) for {publication_number}.")
        return cached_patent

    print(f"CACHE MISS or partial data for {publication_number}. Querying BigQuery...")
    sql_query = f"""
        SELECT
            publication_number, family_id,
            (SELECT text FROM UNNEST(title_localized) WHERE language = 'en' LIMIT 1) as title,
            (SELECT text FROM UNNEST(abstract_localized) WHERE language = 'en' LIMIT 1) as abstract,
            (SELECT text FROM UNNEST(description_localized) WHERE language = 'en' LIMIT 1) as description,
            (SELECT text FROM UNNEST(claims_localized) WHERE language = 'en' LIMIT 1) as claims,
            (SELECT ARRAY_AGG(h.name) FROM UNNEST(inventor_harmonized) h) as inventors,
            (SELECT ARRAY_AGG(h.name) FROM UNNEST(assignee_harmonized) h) as assignees,
            (SELECT ARRAY_AGG(i.code) FROM UNNEST(ipc) i) as ipc_codes,
            (SELECT ARRAY_AGG(c.code) FROM UNNEST(cpc) c) as cpc_codes,
            CASE WHEN priority_date > 0 THEN PARSE_DATE('%Y%m%d', CAST(priority_date AS STRING)) ELSE NULL END as priority_date,
            CASE WHEN filing_date > 0 THEN PARSE_DATE('%Y%m%d', CAST(filing_date AS STRING)) ELSE NULL END as filing_date,
            CASE WHEN publication_date > 0 THEN PARSE_DATE('%Y%m%d', CAST(publication_date AS STRING)) ELSE NULL END as publication_date,
            CASE WHEN grant_date > 0 THEN PARSE_DATE('%Y%m%d', CAST(grant_date AS STRING)) ELSE NULL END as grant_date,
            CASE WHEN COALESCE(priority_date, filing_date) > 0 THEN DATE_ADD(PARSE_DATE('%Y%m%d', CAST(COALESCE(priority_date, filing_date) AS STRING)), INTERVAL 20 YEAR) ELSE NULL END as expiry_date
        FROM `{DATASET_ID}` WHERE publication_number = @pub_num LIMIT 1
    """
    job_config = bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("pub_num", "STRING", publication_number)])
    try:
        df = bq_client.query(sql_query, job_config=job_config).result().to_dataframe()
        if df.empty:
            raise HTTPException(status_code=404, detail="Patent not found in BigQuery.")
        
        patent_data = df.iloc[0].to_dict()
        for key, value in patent_data.items():
            if value is pandas.NaT: patent_data[key] = None

        # Upsert Logic: Efficiently insert or update the full patent data
        stmt = pg_insert(Patent).values(patent_data)
        update_dict = {c.name: c for c in stmt.excluded if c.name not in "id"}
        final_stmt = stmt.on_conflict_do_update(index_elements=['publication_number'], set_=update_dict)
        db.execute(final_stmt)
        db.commit()

        return db.query(Patent).filter(Patent.publication_number == publication_number).first()
        
    except Exception as e:
        db.rollback()
        print(f"An error occurred while fetching/caching patent details: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")
@app.post("/chat", tags=["Chatbot"])
async def chat_with_patents(
    question: str = Body(..., embed=True),
    patent_id: str = Body(..., embed=True),
    db: Session = Depends(get_db)
):
    """Handles chatbot questions based on the context of a single patent, using the cache."""
    if not gemini_model:
        raise HTTPException(status_code=503, detail="Gemini API is not configured or available.")

    try:
        p = await get_patent_details(patent_id, db)
        
        # Helper function to safely join arrays for the prompt
        def safe_join_array(arr) -> str:
            if arr is None: return "N/A"
            valid_items = [str(item) for item in arr if item is not None]
            return ', '.join(valid_items) if valid_items else "N/A"

        assignees_text = safe_join_array(p.assignees)
        inventors_text = safe_join_array(p.inventors)
        
        grant_status = "Granted" if p.grant_date else "Pending/Not Granted"
        grant_date_text = p.grant_date.isoformat() if p.grant_date else "N/A"

        context = f"""
            Publication Number: {p.publication_number or 'N/A'}
            Grant Status: {grant_status}
            Grant Date: {grant_date_text}
            Assignees: {assignees_text}
            Inventors: {inventors_text}
            Title: {p.title or 'N/A'}
            Abstract: {p.abstract or 'N/A'}
            Claims: {(p.claims or 'N/A')[:5000]}
            Description: {(p.description or 'N/A')[:10000]}
        """
        
        prompt = f"""You are a helpful patent analysis assistant. Answer questions based ONLY on the provided patent data. Do not use outside knowledge. If the answer is not in the data, state: 'This information is not available in the provided patent document.'

        Patent Data:
        ---
        {context}
        ---
        
        Question: {question}"""

        # Correctly call the Gemini API
        response = gemini_model.generate_content(prompt)
        return {"answer": response.text}

    except HTTPException as e:
        # Re-raise HTTP exceptions from get_patent_details (e.g., 404)
        raise e
    except Exception as e:
        print(f"An error occurred during chat processing: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")