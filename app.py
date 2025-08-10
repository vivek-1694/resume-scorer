import os
import gradio as gr
import re
from PyPDF2 import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer, util
import spacy
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

embed_model = SentenceTransformer('all-MiniLM-L6-v2')
nlp = spacy.load("en_core_web_sm")


def extract_text(file):
    ext = file.name.split('.')[-1].lower()
    text = ""
    if ext == 'pdf':
        reader = PdfReader(file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    elif ext == 'docx':
        doc = Document(file)
        for para in doc.paragraphs:
            text += para.text + "\n"
    return clean_text(text)

def clean_text(text):
    text = re.sub(r"(?i)name[:\s]+.*", "", text)
    text = re.sub(r"(?i)(email|e-mail)[:\s]+\S+", "", text)
    text = re.sub(r"(?i)phone[:\s]+\S+", "", text)
    text = re.sub(r"\b\d{10}\b", "", text) 
    text = re.sub(r"\S+@\S+", "", text)  
    text = re.sub(r"http\S+", "", text)  
    text = re.sub(r"\baddress[:\s].*", "", text, flags=re.IGNORECASE)
    return text.strip()


def extract_skills_from_text(text):
    doc = nlp(text.lower())
    skills = set()
    for chunk in doc.noun_chunks:
        if 1 < len(chunk.text) <= 4 and chunk.text.strip().isalpha():
            skills.add(chunk.text.strip())
    for ent in doc.ents:
        if ent.label_ in ['ORG', 'PRODUCT', 'SKILL']:
            skills.add(ent.text.strip().lower())
    return {s for s in skills if len(s) > 2}

def match_resume_to_jd_skills(resume_text, jd_skills):
    resume_text_lower = resume_text.lower()
    return {skill for skill in jd_skills if skill.lower() in resume_text_lower}


def extract_years_of_experience(text):
    matches = re.findall(r'(\d+)\+?\s*(?:years|yrs)', text.lower())
    years = [int(m) for m in matches]
    return max(years) if years else None


def get_resume_score(resume_text, job_description):
    resume_embed = embed_model.encode(resume_text, convert_to_tensor=True)
    jd_embed = embed_model.encode(job_description, convert_to_tensor=True)
    semantic_score = util.pytorch_cos_sim(resume_embed, jd_embed).item() * 100

    jd_skills = extract_skills_from_text(job_description)
    matched_skills = match_resume_to_jd_skills(resume_text, jd_skills)
    skill_score = (len(matched_skills) / len(jd_skills)) * 100 if jd_skills else 50

    resume_exp = extract_years_of_experience(resume_text)
    jd_exp = extract_years_of_experience(job_description)

    if jd_exp:
        exp_score = min(100, (resume_exp or 0) / jd_exp * 100)
        weight_sem, weight_skill, weight_exp = 0.25, 0.45, 0.3
    else:
        exp_score = None
        weight_sem, weight_skill, weight_exp = 0.3, 0.7, 0.0

    final_score = (
        weight_sem * semantic_score +
        weight_skill * skill_score +
        (weight_exp * exp_score if exp_score is not None else 0)
    )

    return int(min(final_score, 100)), semantic_score, skill_score, (exp_score if exp_score is not None else "N/A")


def analyze_with_llm(resume_text, job_description):
    prompt = f"""
    You are a professional resume evaluator. Analyze the given resume in the context of the job description below.

    Provide a detailed evaluation including:
    - Skill match: Are the candidate’s skills relevant and well-aligned?
    - Experience match: Does the candidate meet the required experience level?
    - Communication: Are there grammatical or structural issues in the resume?
    - Strengths: What stands out positively in the resume?
    - Weaknesses: Any shortcomings or areas needing improvement?
    - Suggestions: Concrete ways the candidate can improve the resume to better fit the role.

    Start your response with a one-line summary of overall fit (e.g., “Strong match”, “Moderate fit”, etc.), then elaborate section by section.


    Job Description:
    {job_description}

    Resume:
    {resume_text}
    """
    response = client.chat.completions.create(
    model="llama3-70b-8192", 
    messages=[
        {"role": "system", "content": "You are a professional resume evaluator."},
        {"role": "user", "content": prompt}
    ])

    return response.choices[0].message.content.strip()


def analyze_multiple_resumes(files, job_description):
    if not job_description.strip():
        return [("Error", "Job description missing!", "", "", "")]

    results = []
    resume_texts = {}

    for file in files:
        try:
            resume_text = extract_text(file)
            if not resume_text or len(resume_text.strip()) < 50:
                raise ValueError("Resume is too short or unreadable.")

            final, semantic, skill, exp = get_resume_score(resume_text, job_description)
            results.append((os.path.basename(file.name), final, f"{semantic:.1f}%", f"{skill:.1f}%", f"{exp if isinstance(exp, str) else f'{exp:.1f}%'}"))
            resume_texts[os.path.basename(file.name)] = resume_text
        except Exception as e:
            results.append((os.path.basename(file.name), "Error", "", "", str(e)))


    sorted_results = sorted(
        [r for r in results if isinstance(r[1], int)],
        key=lambda x: x[1],
        reverse=True
    )
    top5 = sorted_results[:5]

    # Analyzing top 5 resumes using LLM
    for i, row in enumerate(top5):
        file_name = row[0]
        analysis = analyze_with_llm(resume_texts[file_name], job_description)
        analysis = analysis.replace("\n", "<br>")
        top5[i] = row + (analysis,)

    # Add failed/error ones back
    rest = [r + ("",) for r in results if not isinstance(r[1], int)]
    return top5 + rest


with gr.Blocks(title="Resume Score Evaluator", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    <h1 style='text-align: center; color: #2E86C1;'> Resume Score Evaluator</h1>
    <p style='text-align: center; font-size: 16px; color: #117864;'>
        Upload multiple resumes and compare them against a job description using AI-powered scoring based on semantic match, skills, experience, and deep LLM feedback for top 5.
    </p>
    """)

    with gr.Row():
        resumes = gr.File(label="Upload Resumes", file_types=['.pdf', '.docx'], file_count="multiple")
        job_desc = gr.Textbox(label="Job Description", lines=8, placeholder="Paste job description here...")

    submit = gr.Button("Get Scores", elem_id="submit-btn")

    results_output = gr.Dataframe(
        headers=["Resume File", "Final Score", "Semantic", "Skills", "Experience", "LLM Review"],
        datatype=["str", "number", "str", "str", "str", "str"],
        interactive=False
    )

    submit.click(fn=analyze_multiple_resumes, inputs=[resumes, job_desc], outputs=[results_output])

    gr.HTML("""
    <style>
        #submit-btn button {
            background-color: #2ECC71 !important;
            color: white !important;
            font-size: 16px !important;
            padding: 10px 20px !important;
            border-radius: 10px !important;
            border: none !important;
        }
    </style>
    """)

if __name__ == "__main__":
    demo.launch()
