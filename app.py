import math
from collections import Counter

# ==========================================
# Define the resumes and job descriptions
# ==========================================

RESUMES = [

    {
        "id": "01",
        "name": "Arjun Sharma",
        "skills": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"
    },

    {
        "id": "02",
        "name": "Priya Nair",
        "skills": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"
    },

    {
        "id": "03",
        "name": "Rahul Gupta",
        "skills": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"
    },

    {
        "id": "04",
        "name": "Sneha Patel",
        "skills": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"
    },

    {
        "id": "05",
        "name": "Vikram Singh",
        "skills": "C++, Algoritms, Data Structure, competitive programming, python"
    },

    {
        "id": "06",
        "name": "Ananya Krishnan",
        "skills": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"
    },

    {
        "id": "07",
        "name": "Karan Mehta",
        "skills": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"
    },

    {
        "id": "08",
        "name": "Deepika Rao",
        "skills": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"
    },

    {
        "id": "09",
        "name": "Aditya Kumar",
        "skills": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"
    },

    {
        "id": "10",
        "name": "Meera Iyer",
        "skills": "python, R, statistics, ML, regression, clustering, Power-BI"
    }
]

JDS = [

    {
        "id": "JD-1",
        "company": "Kakao",
        "role": "ML Engineer",

        "requiredskills":
        "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization",

        "preferredskills":
        "NLP, BERT, Feature Engineering, Statistics"
    },

    {
        "id": "JD-2",
        "company": "Naver",
        "role": "Backend Engineer",

        "requiredskills":
        "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes",

        "preferredskills":
        "REST API, CI/CD, Redis"
    },

    {
        "id": "JD-3",
        "company": "Line",
        "role": "Frontend Engineer",

        "requiredskills":
        "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS",

        "preferredskills":
        "Node.js, GraphQL, Redux, Jest, AWS"
    }
]

# ==========================================
# Define the skill aliases
# ==========================================

SKILL_ALIASES = {

    "python": "python",
    "pyhton": "python",

    "java": "java",

    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",

    "typescript": "typescript",
    "typescrpit": "typescript",

    "c++": "cpp",
    "cpp": "cpp",

    "r": "r",
    "kotlin": "kotlin",

    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",

    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",

    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",

    "nlp": "nlp",
    "bert": "bert",

    "xgboost": "xgboost",

    "feature engineering": "feature_engineering",

    "statistics": "statistics",
    "stats": "statistics",

    "regression": "regression",
    "clustering": "clustering",

    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",

    "pandas": "pandas",
    "numpy": "numpy",

    "react": "react",
    "reacts": "react",
    "reactjs": "react",

    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",

    "redux": "redux",
    "tailwind": "tailwind",

    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",

    "jest": "jest",
    "graphql": "graphql",

    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",

    "flask": "flask",

    "spring boot": "spring_boot",
    "springboot": "spring_boot",

    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",

    "microservices": "microservices",

    "sql": "sql",

    "mysql": "mysql",
    "mysq": "mysql",

    "postgresql": "postgresql",
    "postgres": "postgresql",

    "mongodb": "mongodb",
    "redis": "redis",

    "docker": "docker",

    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",

    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",

    "aws": "aws",

    "android": "android",
    "firebase": "firebase",

    "algorithms": "algorithms",
    "algoritms": "algorithms",

    "data structure": "data_structures",
    "data structures": "data_structures",

    "competitive programming": "competitive_programming",

    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",

    "figma": "figma"
}

# ==========================================
# Normalize skills
# ==========================================

def normalize(skills):

    skills = skills.lower().split(", ")

    normalized_skills = []

    for skill in skills:

        if skill in SKILL_ALIASES:

            normalized_skills.append(
                SKILL_ALIASES[skill]
            )

    return normalized_skills

# ==========================================
# Deduplicate skills
# ==========================================

def deduplicate(skills):

    return list(set(skills))

# ==========================================
# Construct vocabulary
# ==========================================

def construct_vocabulary(resumes):

    vocabulary = set()

    for resume in resumes:

        skills = normalize(resume["skills"])

        vocabulary.update(skills)

    return list(vocabulary)

# ==========================================
# Calculate IDF
# ==========================================

def calculate_idf(resumes, vocabulary):

    idf_values = {}

    for skill in vocabulary:

        df = sum(
            1
            for resume in resumes
            if skill in normalize(resume["skills"])
        )

        idf_values[skill] = math.log(
            len(resumes) / df
        )

    return idf_values

# ==========================================
# Calculate TF-IDF
# ==========================================

def calculate_tfidf(resume, idf_values):

    tf_idf = {}

    skills = normalize(resume["skills"])

    for skill in set(skills):

        tf = 1 / len(skills)

        tf_idf[skill] = tf * idf_values[skill]

    return tf_idf

# ==========================================
# Construct JD vector
# ==========================================

def construct_jd_vector(jd, vocabulary):

    jd_vector = {}

    required_skills = normalize(
        jd["requiredskills"]
    )

    preferred_skills = normalize(
        jd["preferredskills"]
    )

    for skill in vocabulary:

        if skill in required_skills or skill in preferred_skills:

            jd_vector[skill] = 1

        else:

            jd_vector[skill] = 0

    return jd_vector

# ==========================================
# Calculate cosine similarity
# ==========================================

def calculate_cosine_similarity(
    resume,
    jd,
    idf_values,
    vocabulary
):

    resume_vector = calculate_tfidf(
        resume,
        idf_values
    )

    jd_vector = construct_jd_vector(
        jd,
        vocabulary
    )

    dot_product = sum(
        resume_vector.get(skill, 0) *
        jd_vector[skill]
        for skill in vocabulary
    )

    magnitude_resume = math.sqrt(
        sum(
            resume_vector.get(skill, 0) ** 2
            for skill in vocabulary
        )
    )

    magnitude_jd = math.sqrt(
        sum(
            jd_vector[skill] ** 2
            for skill in vocabulary
        )
    )

    if magnitude_resume == 0 or magnitude_jd == 0:
        return 0

    return dot_product / (
        magnitude_resume * magnitude_jd
    )

# ==========================================
# Construct vocabulary
# ==========================================

vocabulary = construct_vocabulary(
    RESUMES
)

# ==========================================
# Calculate IDF values
# ==========================================

idf_values = calculate_idf(
    RESUMES,
    vocabulary
)

# ==========================================
# Calculate cosine similarities
# ==========================================

cosine_similarities = {}

for resume in RESUMES:

    for jd in JDS:

        similarity = calculate_cosine_similarity(
            resume,
            jd,
            idf_values,
            vocabulary
        )

        if jd["id"] not in cosine_similarities:

            cosine_similarities[jd["id"]] = []

        cosine_similarities[jd["id"]].append(
            (
                resume["name"],
                similarity
            )
        )

# ==========================================
# Print top 3 candidates
# ==========================================

for jd_id, similarities in cosine_similarities.items():

    similarities.sort(
        key=lambda x: x[1],
        reverse=True
    )

    jd_info = next(
        jd for jd in JDS
        if jd["id"] == jd_id
    )

    print("\n====================================")
    print(
        f"{jd_id} — "
        f"{jd_info['company']} "
        f"({jd_info['role']})"
    )
    print("====================================")

    for name, similarity in similarities[:3]:

        print(
            f"{name} ({similarity:.2f})"
        )