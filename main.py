
from fastapi import FastAPI, HTTPException, Depends , File, UploadFile, Header
from app.ai import match_resume_to_jobs, extract_text_from_pdf ,transcribe_audio_files , extract_entities ,transcribe_audio_file ,extract_features, match_resume_to_job
from app.utils import fetch_posts, fetch_user_cv , fetch_audio_files , transcribe_audio_file ,fetch_applicants, fetch_job_description, download_cv
import tempfile
import os
from pydantic import BaseModel
import requests
from app.ai import analyze_test

app = FastAPI()


import os
import requests
from fastapi import FastAPI, HTTPException

app = FastAPI()

# Laravel API Endpoint
LARAVEL_API_URL = "http://127.0.0.1:8000/api/user_test_answers"
UPDATE_TEST_RESULT_URL = "http://127.0.0.1:8000/api/update_test_result"

# Local directory where audio files are stored
AUDIO_STORAGE_PATH = "C:/Users/user/Desktop/wazefni/public/audio_answers"

@app.post("/process-audio/{user_id}")
def process_audio(user_id: int):
    # Fetch test answers from Laravel
    response = requests.get(f"{LARAVEL_API_URL}/{user_id}")

    if response.status_code != 200:
        raise HTTPException(status_code=400, detail="Failed to fetch audio files from Laravel")

    data = response.json()
    results = data.get("results", [])

    if not results:
        raise HTTPException(status_code=404, detail="No audio files found for this user")

    transcriptions = []
    for result in results:
        audio_url = result["audio_url"]  
        question_text = result["question_text"]

        # Extract the filename from the URL
        audio_filename = os.path.basename(audio_url)  
        audio_file_path = os.path.join(AUDIO_STORAGE_PATH, audio_filename)

        # Check if the audio file exists in the local folder
        if not os.path.exists(audio_file_path):
            raise HTTPException(status_code=404, detail=f"Audio file not found: {audio_file_path}")

        transcribed_text = transcribe_audio_file(audio_file_path)

        # Store question-answer pair
        transcriptions.append({"question": question_text, "answer": transcribed_text})

    # Analyze the answers using the AI model
    score = analyze_test(transcriptions)

    # Update the test result in the Laravel backend
    update_payload = {"result": score}
    update_response = requests.put(f"{UPDATE_TEST_RESULT_URL}/{user_id}", json=update_payload)

    if update_response.status_code != 200:
        raise HTTPException(status_code=400, detail="Failed to update test result in Laravel")

    return {"user_id": user_id, "score": score, "update_status": "Success"}




POSTS_API_URL = "http://127.0.0.1:8000/api/posts"
CV_API_URL = "http://127.0.0.1:8000/api/cvs/pdf"


@app.get("/")
def read_root():
    return {"message": "AI Matching Service"}

@app.post("/rank-jobs")
def rank_jobs(authorization: str = Header(None)):
    try:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Invalid or missing Authorization header")
        
        auth_token = authorization.split("Bearer ")[1]
        posts = fetch_posts(POSTS_API_URL)
        user_cv_pdf = fetch_user_cv(CV_API_URL, auth_token)
        # Save the PDF temporarily and extract text
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_pdf:
            temp_pdf.write(user_cv_pdf)
            temp_pdf_path = temp_pdf.name  # Save the path to close it later
        try:
            resume_text = extract_text_from_pdf(temp_pdf_path)
        finally:
            # Clean up the temporary file
            os.remove(temp_pdf_path)
        # Process NER to extract skills, experience, and languages
        extracted_data = extract_entities(resume_text)
        # Convert extracted data to text input for similarity matching
        structured_resume_text = (
            "Skills: " + ", ".join(extracted_data["skills"]) + ". " +
            "Experience: " + ", ".join(extracted_data["experience"]) + ". " +
            "Languages: " + ", ".join(extracted_data["languages"]) + "."
        )

        # Process data with AI model
        ranked_jobs = match_resume_to_jobs(structured_resume_text, posts)

        # Prepare the response
        return {
            "ranked_jobs": [{"job": job, "score": score} for job, score in ranked_jobs],
            "extracted_data": extracted_data  # Include structured resume data in response
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

LARAVEL_API_URL_APP = "http://127.0.0.1:8000/api/applications/post"
BASE_STORAGE_PATH = "C:/Users/user/Desktop/wazefni/public/pdfs/"  

@app.post("/rank-resumes/{post_id}")
def rank_resumes(post_id: int):
    try:
        # Fetch job description
        job_data = fetch_job_description(LARAVEL_API_URL_APP, post_id)
        if not job_data or "job_description" not in job_data:
            raise HTTPException(status_code=404, detail="Job description not found")

        job_description = job_data["job_description"]

        # Fetch applicants
        applications = fetch_applicants(LARAVEL_API_URL_APP, post_id)
        if not applications:
            raise HTTPException(status_code=404, detail="No applications found for this job")

        ranked_resumes = []

        for application in applications:
            application_id = application.get("application_id")  # Extract application_id
            user_id = application["user_id"]
            user_name = application.get("user_name", "Unknown")  # Extract user_name
            test_result = float(application.get("test_result", 0)) 
            cv_relative_path = application.get("cv")  

            if not cv_relative_path:
                print(f"Skipping application {application_id}: CV path is missing")
                continue  

            # Extract the filename from the relative path
            cv_filename = os.path.basename(cv_relative_path)

            # Construct the full absolute path
            pdf_path = os.path.join(BASE_STORAGE_PATH, cv_filename)

            # Check if the file exists
            if not os.path.exists(pdf_path):
                print(f"Skipping application {application_id}: CV file not found at {pdf_path}")
                continue

            # Extract text from resume
            resume_text = extract_text_from_pdf(pdf_path)
            if not resume_text.strip():
                print(f"Skipping application {application_id}: Extracted text is empty")
                continue

            # Extract structured information from the resume
            extracted_data = extract_entities(resume_text)

            # Format structured text for similarity comparison
            structured_resume_text = (
                f"Skills: {', '.join(extracted_data['skills'])}. "
                f"Experience: {', '.join(extracted_data['experience'])}. "
                f"Languages: {', '.join(extracted_data['languages'])}."
            )

            # Compute resume-job similarity score
            resume_score = match_resume_to_job(structured_resume_text, job_description)

            # Calculate final score (70% resume match, 30% test result)
            final_score = (0.7 * resume_score) + (0.3 * test_result)

            ranked_resumes.append({
                "application_id": application_id,  # Include application_id in response
                "user_id": user_id,
                "user_name": user_name,  
                "cv_path": pdf_path,
                "resume_score": resume_score,
                "test_result": test_result,
                "final_score": final_score,
                "extracted_data": extracted_data
            })

        # Sort resumes by highest final score
        ranked_resumes.sort(key=lambda x: x["final_score"], reverse=True)

        return {"job_id": post_id, "ranked_resumes": ranked_resumes}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
