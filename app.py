import streamlit as st
import pandas as pd
import numpy as np
from src.data_loader import DataLoader
from src.embedder import Embedder
from src.store import Store
from src.search import SemanticSearchEngine
import os
import json

# Page configuration
st.set_page_config(
    page_title="Udemy Course Semantic Search",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .course-card {
        border: 1px solid #ddd;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        background-color: #f9f9f9;
    }
    .course-title {
        font-size: 18px;
        font-weight: bold;
        color: #1f77b4;
    }
    .course-price {
        font-size: 16px;
        font-weight: bold;
        color: #2ca02c;
    }
    .course-rating {
        color: #ff7f0e;
    }
    .similarity-score {
        background-color: #1f77b4;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 12px;
    }
    .free-course {
        background-color: #e8f5e8;
        border-color: #2ca02c;
    }
    .paid-course {
        background-color: #fff3e0;
        border-color: #ff7f0e;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_components():
    """Initialize all components with caching"""
    # Load data - assuming your data is in JSON format
    try:
        # Try to load as JSON first
        data = pd.read_json("data/raw/udemy_courses.json", lines=True)
    except:
        # Fall back to CSV if JSON doesn't exist
        data_loader = DataLoader("data/raw/udemy_output_All_Finance__Accounting_p1_p626.csv")
        data = data_loader.load_data()
    
    # Initialize embedder and store
    embedder = Embedder()
    store = Store(
        index_path="data/indices/courses_index.faiss",
        metadata_path="data/metadata/udemy_courses_metadata.json"
    )
    
    # Initialize search engine
    search_engine = SemanticSearchEngine(store, embedder)
    
    return data, search_engine

def display_course_card(result):
    """Display a course card with your metadata"""
    card_class = "free-course" if not result.get('is_paid', False) else "paid-course"
    
    with st.container():
        st.markdown(f"""
        <div class="course-card {card_class}">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span class="course-title">{result.get('title', 'No title')}</span>
                <span class="similarity-score">Score: {result.get('similarity', 0):.3f}</span>
            </div>
            <div style="display: flex; justify-content: space-between; flex-wrap: wrap; margin: 10px 0;">
                <span class="course-price">{'Free' if not result.get('is_paid', False) else 'Paid'}: ${result.get('price', 0):.2f}</span>
                <span class="course-rating">⭐ {result.get('rating', 0):.1f} ({result.get('num_reviews', 0):,} reviews)</span>
                <span>📅 {result.get('published_year', 'N/A')}</span>
            </div>
            <p><strong>URL:</strong> <a href="https://www.udemy.com{result.get('url', '#')}" target="_blank">View Course</a></p>
        </div>
        """, unsafe_allow_html=True)

def main():
    st.title("🎓 Udemy Course Semantic Search Engine")
    st.markdown("Search through Udemy courses using semantic understanding")
    
    # Initialize components
    data, search_engine = initialize_components()
    
    # Build index if not exists
    if search_engine.store.is_empty():
        with st.spinner("Building semantic search index... This may take a few minutes."):
            search_engine.build_index_from_dataframe(data)
    
    # Sidebar filters
    with st.sidebar:
        st.header("🔍 Search Filters")
        
        # Price filter
        price_range = search_engine.get_price_range()
        max_price = st.slider(
            "Maximum Price ($)",
            min_value=0,
            max_value=int(price_range[1]) + 100,
            value=int(price_range[1]),
            step=10
        )
        
        # Year filter
        unique_years = search_engine.get_unique_years()
        min_year = st.slider(
            "Minimum Publication Year",
            min_value=min(unique_years) if unique_years else 2010,
            max_value=max(unique_years) if unique_years else 2024,
            value=min(unique_years) if unique_years else 2010,
            step=1
        )
        
        # Rating filter
        min_rating = st.slider(
            "Minimum Rating",
            min_value=0.0,
            max_value=5.0,
            value=3.0,
            step=0.1
        )
        
        # Course type filter
        course_type = st.selectbox(
            "Course Type",
            ["All", "Paid Only", "Free Only"]
        )
        
        # Minimum reviews filter
        min_reviews = st.slider(
            "Minimum Reviews",
            min_value=0,
            max_value=100000,
            value=100,
            step=100
        )
        
        # Number of results
        top_k = st.slider(
            "Number of Results",
            min_value=1,
            max_value=20,
            value=10,
            step=1
        )
    
    # Prepare filters
    filters = {
        'max_price': max_price,
        'min_year': min_year,
        'min_rating': min_rating,
        'min_reviews': min_reviews
    }
    
    if course_type == "Paid Only":
        filters['is_paid_only'] = True
    elif course_type == "Free Only":
        filters['max_price'] = 0  # Free courses have price 0
    
    # Main search interface
    col1, col2 = st.columns([3, 1])
    
    with col1:
        query = st.text_input(
            "🔍 Search for courses:",
            placeholder="Enter course topics, skills, or subjects...",
            help="Try: 'SQL', 'data science', 'financial analysis', 'PMP certification'"
        )
    
    with col2:
        search_button = st.button("Search", type="primary", use_container_width=True)
    
    # Perform search
    if search_button and query:
        with st.spinner("Searching for relevant courses..."):
            results = search_engine.search(query, top_k=top_k, filters=filters)
        
        if results:
            st.success(f"Found {len(results)} relevant courses")
            
            # Display results
            for result in results:
                display_course_card(result)
        else:
            st.warning("No courses found matching your criteria. Try adjusting your search or filters.")
    
    # Display statistics when no search is performed
    elif not query:
        st.info("💡 Enter a search query to find relevant courses. You can search by topic, skill, or course content.")
        
        # Display some statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Courses", search_engine.store.get_index_size())
        with col2:
            st.metric("Price Range", f"${price_range[0]} - ${price_range[1]}")
        with col3:
            st.metric("Years Covered", f"{min(unique_years)} - {max(unique_years)}" if unique_years else "N/A")
        with col4:
            paid_count = sum(1 for item in search_engine.store.metadata if item.get('is_paid', False))
            st.metric("Paid Courses", f"{paid_count} / {search_engine.store.get_index_size()}")
        
        # Show sample courses
        st.subheader("📚 Sample Courses")
        sample_results = search_engine.search("data science business", top_k=3)
        for result in sample_results:
            display_course_card(result)

if __name__ == "__main__":
    main()