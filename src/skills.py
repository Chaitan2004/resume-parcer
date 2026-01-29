from sklearn.feature_extraction.text import TfidfVectorizer

import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")

os.makedirs(MODEL_DIR, exist_ok=True)

SKILLS = [
    "python", "r", "java", "scala", "c++", "sql", "javascript", "typescript", "go", "rust",
    "pandas", "numpy", "scipy", "polars", "dask",
    "machine learning", "deep learning", "nlp", "computer vision", "reinforcement learning",
    "scikit learn", "scikit-learn", "tensorflow", "pytorch", "keras", "jax",
    "hugging face", "langchain", "llama index", "openai api",
    "data science", "data analysis", "data engineering", "data visualization", "statistics", "a b testing",
    "tableau", "power bi", "seaborn", "matplotlib", "plotly", "dash", "streamlit",
    "spark", "hadoop", "hive", "kafka", "airflow", "dbt",
    "mongodb", "postgres", "mysql", "redshift", "snowflake", "bigquery",
    "flask", "django", "fastapi", "sanic",
    "react", "next js", "vue js", "angular",
    "node js", "express js", "socket io", "websockets",
    "html", "css", "tailwind css", "bootstrap",
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible",
    "git", "github", "gitlab", "jenkins", "github actions", "ci cd",
    "linux", "bash",
    "mlflow", "kubeflow", "sagemaker", "vertex ai", "bentoml",
    "wandb", "comet ml", "neptune ai",
    "leadership", "communication", "teamwork", "problem solving",
    "agile", "scrum", "project management", "stakeholder management",
    "presentation skills", "technical writing",
    "business intelligence", "product analytics", "customer segmentation",
    "sql optimization", "etl pipelines", "data pipelines",
    "excel", "google sheets", "jira", "confluence", "notion"
]

# Build semantic space
_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english"
)

_vectorizer.fit(SKILLS)

joblib.dump(_vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
print("vectorizer stored successfully")


