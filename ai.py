import torch
from transformers import RobertaTokenizer, RobertaModel
import requests
import PyPDF2
import speech_recognition as sr
import spacy
import operator


#  Initialize the tokenizer and model (Fix for "tokenizer is not defined")
tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
model = RobertaModel.from_pretrained("roberta-base")


# Load the trained model
nlp = spacy.load("C:/Users/user/Desktop/fastApi/app/models/model-best")

# Define score mapping
score_mapping = {
    "10-30%": 20,
    "31-70%": 50,
    "71-100%": 80
}

def analyze_test(transcriptions):
    """
    Analyze the question-answer pairs and return an average score.
    """
    total_score = 0
    num_questions = len(transcriptions)

    for qa in transcriptions:
        question = qa["question"]
        answer = qa["answer"]
        combined_text = f"{question} {answer}"  # Concatenate question and answer

        doc = nlp(combined_text)
        predicted_category, _ = max(doc.cats.items(), key=operator.itemgetter(1))
        score = score_mapping.get(predicted_category, 50)  # Default to 50 if not found
        total_score += score

        print(f"Q: {question}\nA: {answer}\nPredicted: {predicted_category}, Score: {score}%\n")

    # Calculate the average score
    return total_score / num_questions if num_questions > 0 else 0



def transcribe_audio_file(audio_file_path):
    """
    Transcribes audio from a file using Google Speech Recognition engine.
    """
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_file_path) as source:
        audio = recognizer.record(source)  # Read the entire file

    try:
        return recognizer.recognize_google(audio)
    except sr.UnknownValueError:
        return "Could not understand the audio"
    except sr.RequestError as e:
        return f"API request error: {e}"




def transcribe_audio_files(audio_file_paths):
    """
    Transcribes multiple audio files and returns a dictionary of results.
    """
    r = sr.Recognizer()
    transcriptions = {}

    for file_path in audio_file_paths:
        with sr.AudioFile(file_path) as source:
            audio = r.record(source)

        try:
            text = r.recognize_google(audio)
        except sr.UnknownValueError:
            text = "Could not understand audio"
        except sr.RequestError as e:
            text = f"API error: {e}"

        transcriptions[file_path] = text

        # Clean up temporary file
        os.remove(file_path)

    return transcriptions


# Load spaCy model

def extract_text_from_pdf(pdf_path):
    text = ""
    with open(pdf_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text

    
nlp1 = spacy.load("C:/Users/user/Desktop/fastApi/app/models/ResumeAnalyzer")

def extract_entities(text):
    doc = nlp1(text)

    skills = set()
    experience = set()
    languages = set()

    for ent in doc.ents:
        if ent.label_ == "SKILL":
            skills.add(ent.text)
        elif ent.label_ == "DATE":
            experience.add(ent.text)
        elif ent.label_ == "LANGUAGE":
            languages.add(ent.text)

    return {
        "skills": list(skills),
        "experience": list(experience),
        "languages": list(languages)
    }

# Function to extract features for ranking
def extract_features(text):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        embeddings = outputs.last_hidden_state.mean(dim=1)
    return embeddings

# Function to match a resume (text) to jobs
def match_resume_to_jobs(resume_text, job_data):
    # Extract structured features (skills, experience, language)
    extracted_data = extract_entities(resume_text)
    
    # Convert structured data back into a text representation
    structured_resume_text = (
        "Skills: " + ", ".join(extracted_data["skills"]) + ". " +
        "Experience: " + ", ".join(extracted_data["experience"]) + ". " +
        "Languages: " + ", ".join(extracted_data["languages"]) + "."
    )
    
    # Extract feature embeddings
    resume_features = extract_features(structured_resume_text)

    job_descriptions = [job['description'] for job in job_data]
    job_features = [extract_features(jd) for jd in job_descriptions]

    similarity_scores = [
        torch.cosine_similarity(resume_features, job_feature, dim=1).item()
        for job_feature in job_features
    ]

    ranked_jobs = sorted(zip(job_data, similarity_scores), key=lambda x: x[1], reverse=True)
    return ranked_jobs


def match_resume_to_job(resume_text, job_description):
    """Compare resume features with a single job description"""

    resume_features = extract_features(resume_text)
    job_features = extract_features(job_description)
    similarity_score = torch.cosine_similarity(resume_features, job_features, dim=1).item()
    return similarity_score
