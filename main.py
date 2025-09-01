import json
import math
import os
import pandas
from datetime import date

# --- FastAPI and Database Imports ---
from fastapi import FastAPI, HTTPException, Query, Body, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, Integer, String, Date, ARRAY, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.ext.declarative import declarative_base

# --- BigQuery and Google Service Imports ---
from google.cloud import bigquery
from google.oauth2 import service_account

# --- Natural Language Processing and Environment Imports ---
import nltk
from nltk.stem import PorterStemmer
import google.generativeai as genai
from dotenv import load_dotenv

# --- Load environment variables from .env file ---
load_dotenv()

# ==============================================================================
# 1. APPLICATION CONFIGURATION
# ==============================================================================

# --- BigQuery Configuration ---
KEY_PATH = "D:/practice/service-account.json"
PROJECT_ID = "automated-rune-470206-c6"
DATASET_ID = "patents-public-data.patents.publications"

# --- PostgreSQL Database Configuration ---
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in .env file or environment.")

# ==============================================================================
# 2. DATABASE SETUP (POSTGRESQL WITHSQLALCHEMY)
# ==============================================================================

# --- SQLAlchemy Engine and Session ---
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# --- ORM Model for the 'patents' table (Level 1 Cache) ---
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

# --- NEW: ORM Model for the 'search_cache' table (Level 2 Cache) ---
class SearchCache(Base):
    __tablename__ = 'search_cache'
    id = Column(Integer, primary_key=True, index=True)
    # A unique key generated from all search parameters
    query_key = Column(String, unique=True, index=True, nullable=False)
    total_results = Column(Integer)
    total_pages = Column(Integer)
    # The ordered list of patent IDs for this specific page of results
    publication_numbers = Column(ARRAY(String))
    created_at = Column(Date, default=date.today)


# --- Dependency to get a DB session for each request ---
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ==============================================================================
# 3. EXTERNAL SERVICE CLIENTS (BIGQUERY & GEMINI)
# ==============================================================================

# --- BigQuery Client ---
try:
    credentials = service_account.Credentials.from_service_account_file(KEY_PATH)
    bq_client = bigquery.Client(credentials=credentials, project=PROJECT_ID)
    print("Successfully connected to BigQuery.")
except Exception as e:
    print(f"FATAL: Could not authenticate with BigQuery. Error: {e}")
    exit()

# --- Gemini API Client ---
try:
    GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not found in .env file or environment.")
    genai.configure(api_key=GOOGLE_API_KEY)
    gemini_model = genai.GenerativeModel('gemini-1.5-pro-latest')
    print("Successfully configured Gemini API.")
except Exception as e:
    print(f"FATAL: Could not configure Gemini API. Error: {e}")
    gemini_model = None

# ==============================================================================
# 4. HELPER FUNCTIONS & SHARED LOGIC
# ==============================================================================

# --- Load Synonyms from External File ---
def load_synonyms(filepath: str) -> dict:
    try:
        with open(filepath, 'r') as f: return json.load(f)
    except: return {}
SYNONYM_MAP = load_synonyms("synonyms.json")

# --- Safely Join Arrays ---
def safe_join_array(arr) -> str:
    if arr is None: return "N/A"
    if hasattr(arr, 'size') and arr.size == 0: return "N/A"
    if isinstance(arr, list) and len(arr) == 0: return "N/A"
    valid_items = [str(item) for item in arr if item is not None]
    if not valid_items: return "N/A"
    return ', '.join(valid_items)

# --- Pandas DataFrame to SQLAlchemy Model Converter ---
def df_row_to_patent_model(row: pandas.Series) -> Patent:
    patent_data = row.to_dict()
    for key, value in patent_data.items():
        if value is pandas.NaT:
            patent_data[key] = None
    return Patent(**patent_data)


# ==============================================================================
# 5. FASTAPI APPLICATION & ENDPOINTS
# ==============================================================================

app = FastAPI(
    title="Intelligent Patent Search API",
    description="An API to search patents and interact with a Gemini-powered chatbot, with a PostgreSQL caching layer.",
    version="4.0.0", # Major version change for new caching logic
)

# --- CORS Middleware ---
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# --- Startup Event to Create Database Tables ---
@app.on_event("startup")
def on_startup():
    print("Application startup: Creating database tables if they don't exist...")
    Base.metadata.create_all(bind=engine)
    print("Database tables are ready.")


# --- Search Endpoint (Rewritten with Caching Logic) ---
@app.get("/search", tags=["Patents"])
async def search_patents(
    query: str = Query(..., min_length=3),
    limit: int = Query(25, gt=0, le=100),
    page: int = Query(1, gt=0),
    sort: str = Query("date_desc"),
    filing_date_after: str = Query(None, description="Filter for patents filed after this date. Format: YYYY-MM-DD", regex=r"^\d{4}-\d{2}-\d{2}$"),
    db: Session = Depends(get_db)
):
    # 1. CREATE A UNIQUE KEY FOR THIS SPECIFIC SEARCH
    query_key = f"q={query}|l={limit}|p={page}|s={sort}|fda={filing_date_after}"
    
    # 2. CHECK THE SEARCH CACHE
    cached_search = db.query(SearchCache).filter(SearchCache.query_key == query_key).first()
    if cached_search:
        print(f"SEARCH CACHE HIT for key: {query_key}")
        # If we have the list of IDs, fetch the actual patent data from our primary patent cache
        if cached_search.publication_numbers:
            # Query patents and create a map for quick lookup
            patents_map = {p.publication_number: p for p in db.query(Patent).filter(Patent.publication_number.in_(cached_search.publication_numbers)).all()}
            # Reorder the results based on the cached order
            ordered_patents = [patents_map[pub_num] for pub_num in cached_search.publication_numbers if pub_num in patents_map]
            
            return {
                "total_results": cached_search.total_results,
                "page": page,
                "limit": limit,
                "total_pages": cached_search.total_pages,
                "patents": ordered_patents
            }
        else: # Cached result with no patents (e.g., page 5 of 4)
            return {"patents": [], "page": page, "limit": limit, "total_results": 0, "total_pages": 0}

    print(f"SEARCH CACHE MISS for key: {query_key}. Querying BigQuery...")
    # 3. CACHE MISS: EXECUTE BIGQUERY SEARCH
    stemmer = PorterStemmer()
    search_words = query.lower().split()
    per_word_clauses = []
    
    for word in search_words:
        expanded_terms = {word, stemmer.stem(word)}
        if word in SYNONYM_MAP:
            expanded_terms.update(SYNONYM_MAP[word])
        term_or_clauses = [f"LOWER(text) LIKE '%{term}%'" for term in expanded_terms]
        word_clause_group = " OR ".join(term_or_clauses)
        full_word_clause = f"""(EXISTS(SELECT 1 FROM UNNEST(title_localized) WHERE language = 'en' AND ({word_clause_group})) OR EXISTS(SELECT 1 FROM UNNEST(abstract_localized) WHERE language = 'en' AND ({word_clause_group})))"""
        per_word_clauses.append(full_word_clause)
    
    where_clause = "WHERE " + " AND ".join(per_word_clauses)

    # BUG FIX: Correctly use the filing_date_after parameter
    if filing_date_after:
        filing_date_int = int(filing_date_after.replace("-", ""))
        where_clause += f" AND filing_date > {filing_date_int}"

    sort_options = {"date_desc": "publication_date DESC", "date_asc": "publication_date ASC"}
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
        count_job = bq_client.query(count_sql, job_config=job_config, timeout=180)
        total_results = list(count_job.result())[0]['total_results']
        
        if total_results == 0:
             return {"patents": [], "page": page, "limit": limit, "total_results": 0, "total_pages": 0}
        
        data_job = bq_client.query(data_sql, job_config=job_config, timeout=180)
        df = data_job.result().to_dataframe()
        
        # 4. PROCESS AND CACHE THE RESULTS
        patents_list = json.loads(df.to_json(orient="records", date_format="iso", default_handler=str))
        publication_numbers_for_this_page = [p['publication_number'] for p in patents_list]
        total_pages = math.ceil(total_results / limit)
        
        # Add the search result to the SearchCache table
        new_cached_search = SearchCache(
            query_key=query_key,
            total_results=total_results,
            total_pages=total_pages,
            publication_numbers=publication_numbers_for_this_page

            
        )
        db.add(new_cached_search)
        
        # Add the individual patents to the Patent table (if they don't already exist)
        existing_patents_in_db = {p.publication_number for p in db.query(Patent.publication_number).filter(Patent.publication_number.in_(publication_numbers_for_this_page)).all()}
        
        for patent_data in patents_list:
            if patent_data['publication_number'] not in existing_patents_in_db:
                # We only have summary data, but we cache it. Detail view will fill in the rest.
                new_patent = Patent(**patent_data)
                db.add(new_patent)

        db.commit()

        return {
            "total_results": total_results,
            "page": page,
            "limit": limit,
            "total_pages": total_pages,
            "patents": patents_list
        }
    except Exception as e:
        db.rollback() # Rollback any partial commits on error
        print(f"An error occurred during BigQuery search: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")


# --- Patent Detail Endpoint (with Caching) ---
@app.get("/patent/{publication_number}", tags=["Patents"])
async def get_patent_details(publication_number: str, db: Session = Depends(get_db)):
    print(f"Fetching details for patent: {publication_number}...")
    
    cached_patent = db.query(Patent).filter(Patent.publication_number == publication_number).first()
    # Check if the cached record is just a summary (description is null)
    if cached_patent and cached_patent.description is not None:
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
        query_job = bq_client.query(sql_query, job_config=job_config)
        df = query_job.result().to_dataframe()

        if df.empty:
            raise HTTPException(status_code=404, detail="Patent not found in BigQuery.")
        
        patent_data = df.iloc[0].to_dict()
        
        # Upsert logic: Update if exists, insert if not
        if cached_patent:
            # Update the existing summary record with full details
            for key, value in patent_data.items():
                if value is pandas.NaT: value = None
                setattr(cached_patent, key, value)
            db.commit()
            db.refresh(cached_patent)
            print(f"UPDATED {publication_number} in cache with full details.")
            return cached_patent
        else:
            # Insert a new full record
            patent_to_cache = df_row_to_patent_model(df.iloc[0])
            db.add(patent_to_cache)
            db.commit()
            db.refresh(patent_to_cache)
            print(f"SAVED {publication_number} to cache.")
            return patent_to_cache
        
    except Exception as e:
        db.rollback()
        print(f"An error occurred while fetching/caching patent details: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")


# --- RAG Chatbot Endpoint (with Caching) ---
@app.post("/chat", tags=["Chatbot"])
async def chat_with_patents(
    question: str = Body(..., embed=True),
    patent_id: str = Body(None, embed=True),
    db: Session = Depends(get_db)
):
    if not gemini_model:
        raise HTTPException(status_code=503, detail="Gemini API is not configured or available.")

    if not patent_id:
        raise HTTPException(status_code=400, detail="This chat endpoint requires a `patent_id` for context.")

    try:
        p = await get_patent_details(patent_id, db)
        
        assignees_text = safe_join_array(p.assignees)
        inventors_text = safe_join_array(p.inventors)
        ipc_codes_text = safe_join_array(p.ipc_codes)
        cpc_codes_text = safe_join_array(p.cpc_codes)
        
        if p.grant_date:
            grant_status = "Granted"
            grant_date_text = p.grant_date.isoformat()
        else:
            grant_status = "Pending/Not Granted"
            grant_date_text = "N/A"

        description_text = (p.description or 'N/A')[:15000]

        context = f"""
            Publication Number: {p.publication_number or 'N/A'}
            Grant Status: {grant_status}
            Grant Date: {grant_date_text}
            Assignees: {assignees_text}
            Inventors: {inventors_text}
            IPC Codes: {ipc_codes_text}
            CPC Codes: {cpc_codes_text}
            Title: {p.title or 'N/A'}
            Abstract: {p.abstract or 'N/A'}
            Claims: {p.claims or 'N/A'}
            Description: {description_text}
        """
        
        prompt = f"""You are a helpful patent analysis assistant. Answer questions based ONLY on the provided patent data. Do not use outside knowledge. If the answer is not in the data, state: 'This information is not available in the provided patent document.'

        Patent Data:
        ---
        {context}
        ---
        
        Question: {question}"""

        response = gemini_model.generate_content(prompt)
        return {"answer": response.text}

    except HTTPException as e:
        raise e
    except Exception as e:
        print(f"An error occurred during chat processing: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")