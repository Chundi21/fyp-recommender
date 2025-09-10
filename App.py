import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel
import difflib

# --- Load dataset ---
@st.cache_data
def load_data():
    df = pd.read_csv("udemy_courses.csv")
    df['course_title'] = df['course_title'].fillna('')
    df['subject'] = df['subject'].fillna('')
    df['level'] = df['level'].fillna('')
    df['combined_features'] = df['course_title'] + " " + df['subject'] + " " + df['level']
    return df

df = load_data()

# --- Prepare similarity matrices ---
@st.cache_resource
def build_models(df):
    # Content-Based
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['combined_features'])
    cbf_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

    # Collaborative
    numeric_features = df[['num_subscribers', 'num_reviews', 'num_lectures', 'content_duration']].fillna(0)
    cf_sim = cosine_similarity(numeric_features, numeric_features)

    # Hybrid
    alpha, beta = 0.6, 0.4
    hybrid_sim = alpha * cbf_sim + beta * cf_sim

    return cbf_sim, cf_sim, hybrid_sim

cbf_sim, cf_sim, hybrid_sim = build_models(df)

# --- Recommendation function ---
def get_recommendations(title, sim_matrix, top_n=5):
    all_titles = df['course_title'].tolist()
    close_matches = difflib.get_close_matches(title, all_titles, n=1, cutoff=0.5)
    if not close_matches:
        return pd.DataFrame([{"Message": f"'{title}' not found"}])
    
    idx = df[df['course_title'] == close_matches[0]].index[0]
    sim_scores = list(enumerate(sim_matrix[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]
    course_indices = [i[0] for i in sim_scores]
    
    return df[['course_title', 'subject', 'level', 'num_subscribers']].iloc[course_indices]

# --- Streamlit UI ---
st.title("🎓 Hybrid Course Recommendation System")
st.write("Enter a course title below to see recommendations (CBF, CF, Hybrid).")

course_input = st.text_input("Enter course title:")

model_choice = st.radio(
    "Choose recommendation model:",
    ("Content-Based Filtering", "Collaborative Filtering", "Hybrid")
)

if st.button("Get Recommendations"):
    if model_choice == "Content-Based Filtering":
        results = get_recommendations(course_input, cbf_sim)
    elif model_choice == "Collaborative Filtering":
        results = get_recommendations(course_input, cf_sim)
    else:
        results = get_recommendations(course_input, hybrid_sim)
    
    st.subheader(f"Top Recommendations using {model_choice}:")
    st.table(results)