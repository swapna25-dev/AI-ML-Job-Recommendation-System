"""import streamlit as st
import pandas as pd

# Load dataset
data = pd.read_csv("jobs_dataset.csv")

st.title("Smart Job Recommendation System")

st.write("Enter your skills to get job recommendations")

# User input
user_skills = st.text_input("Enter your skills (comma separated)")

if st.button("Recommend Jobs"):

    skills = user_skills.split(",")
    recommended_jobs = []

    for index, row in data.iterrows():
        job_skills = row['skills'].lower()

        for skill in skills:
            if skill.strip().lower() in job_skills:
                recommended_jobs.append(row)

    recommended_jobs = pd.DataFrame(recommended_jobs).drop_duplicates()

    if len(recommended_jobs) > 0:
        st.subheader("Recommended Jobs")
        st.write(recommended_jobs)
    else:
        st.write("No matching jobs found")

        #run commans -> python -m streamlit run app.py"""

#another better code
"""import streamlit as st
import pandas as pd

# Page title
st.set_page_config(page_title="Smart Job Recommendation System")

st.title("💼 Smart Job Recommendation System")
st.write("Enter your skills and get the best job recommendations")

# Load dataset
data = pd.read_csv("jobs_dataset.csv")

# User input
user_skills = st.text_input("Enter your skills (comma separated)")

if st.button("🔍 Recommend Jobs"):

    skills = user_skills.split(",")
    recommended_jobs = []

    for index, row in data.iterrows():
        job_skills = row['skills'].lower()

        for skill in skills:
            if skill.strip().lower() in job_skills:
                recommended_jobs.append(row)

    recommended_jobs = pd.DataFrame(recommended_jobs).drop_duplicates()

    if len(recommended_jobs) > 0:
        st.success("Jobs Found ✅")
        st.dataframe(recommended_jobs)
    else:
        st.error("No matching jobs found")"""

#aiml project la convert cheddam
import streamlit as st
import pandas as pd
import pdfplumber
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("AI/ML Smart Job Recommendation System")

# Load dataset
data = pd.read_csv("jobs_dataset.csv")

# Train ML model (TF-IDF)
vectorizer = TfidfVectorizer()
skills_matrix = vectorizer.fit_transform(data['skills'])

# -------------------------
# Resume Analyzer
# -------------------------

st.header("Upload Resume")

uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

resume_text = ""

if uploaded_file is not None:

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            resume_text += page.extract_text()

    st.subheader("Extracted Resume Text")
    st.write(resume_text[:500])

# -------------------------
# Job Recommendation
# -------------------------

if resume_text != "":

    user_vector = vectorizer.transform([resume_text])

    similarity = cosine_similarity(user_vector, skills_matrix)

    similarity_scores = similarity.flatten()

    top_indexes = similarity_scores.argsort()[-5:][::-1]

    st.subheader("Recommended Jobs")

    for i in top_indexes:
        st.write("Job Title:", data.iloc[i]['job_title'])
        st.write("Location:", data.iloc[i]['location'])
        st.write("Salary:", data.iloc[i]['salary'])
        st.write("Skills:", data.iloc[i]['skills'])
        st.write("---")

# -------------------------
# Job Demand Analytics
# -------------------------

st.header("Job Market Analytics")

all_skills = " ".join(data['skills']).split()

skill_series = pd.Series(all_skills)

skill_counts = skill_series.value_counts().head(10)

fig, ax = plt.subplots()

ax.bar(skill_counts.index, skill_counts.values)

plt.xticks(rotation=45)

plt.title("Top Skills Demand")

plt.ylabel("Number of Jobs")

st.pyplot(fig)