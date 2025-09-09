# 📚 Semantic Search with FAISS + Streamlit + SentenceTransformers

This project is a simple **semantic search engine** demo built to understand the underlying architecture of how search systems like Google work.  
It uses **course descriptions** from a Kaggle Udemy dataset and allows users to query courses semantically (not just keyword matching).

---

## 🚀 Features
- Load dataset (Udemy courses CSV)
- Generate **embeddings** with [SentenceTransformers](https://www.sbert.net/)
- Store & search embeddings using **FAISS (Vector DB)**
- Interactive **Streamlit UI** for testing semantic search
- Returns **course title, description, and URL**

---

## 🛠️ Tech Stack
- [FAISS](https://faiss.ai/) — vector database for similarity search
- [SentenceTransformers](https://www.sbert.net/) — embeddings
- [Streamlit](https://streamlit.io/) — UI demo
- [Pandas](https://pandas.pydata.org/) — dataset handling
- [Docker](https://www.docker.com/) — containerization (optional)

---


---

## ⚡ Getting Started

1. **Clone the repo**
```bash
git clone https://github.com/<your-org>/liora-ai-semantic-search.git
cd liora-ai-semantic-search
```

2. **Install Dependences**
```bash
pip install -r requirments.txt
```

3. **Run the streamlit app**
```bash
streamlit run app.py
```

4. **Open Browser**
- Navigate to `http://localhost:8501` and try queries like:
    - "machine learning beginner"
    - "python data analysis"
    - "deep learning advanced"

---------

**📝 Lessons Learned**

- How to work with vector databases (FAISS)
- Turning confusion into working code
- The importance of architecture & file structuring
- Building small demos before tackling large-scale systems

---------

**📌 Next Steps**

- Integrate with FastAPI for production API
- Replace FAISS with Postgres + pgvector
- Deploy with Docker + CI/CD

-----------

**📷 Demo Screenshot**
![DemoImage](images/image.png)

-----------

**🙌 Acknowledgements**

- Dataset: [Kaggle Udemy Courses Dataset](https://www.kaggle.com/datasets/jilkothari/finance-accounting-courses-udemy-13k-course?resource=download)
- Libraries: FAISS, SentenceTransformers, Streamlit