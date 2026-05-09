import requests
import os
import tempfile
import speech_recognition as sr

def fetch_audio_files(audio_url):
    """Download an audio file and return the temporary path."""
    response = requests.get(audio_url)
    if response.status_code != 200:
        raise Exception(f"Failed to download audio file: {audio_url}")

    temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    temp_audio.write(response.content)
    temp_audio.close()
    
    return temp_audio.name


def transcribe_audio_file(audio_file_path):
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_file_path) as source:
        audio = recognizer.record(source)
    return recognizer.recognize_google(audio)  


def fetch_posts(api_url):
    response = requests.get(api_url)
    if response.status_code == 200:
        return response.json()
    else:
        raise Exception(f"Failed to fetch posts: {response.text}")

def fetch_user_cv(api_url, auth_token):
    headers = {"Authorization": f"Bearer {auth_token}"}
    response = requests.get(api_url, headers=headers)
    if response.status_code == 200:
        return response.content  # Return raw binary data (PDF)
    else:
        raise Exception(f"Failed to fetch CV: {response.text}")

import requests



def fetch_job_description(api_url, post_id):
    """Fetch job description from Laravel backend"""
    response = requests.get(f"{api_url}/{post_id}")
    if response.status_code == 200:
        return response.json()
    else:
        return None

def fetch_applicants(api_url, post_id):
    """Fetch all applicants for a specific job post"""
    response = requests.get(f"{api_url}/{post_id}") 
    if response.status_code == 200:
        data = response.json()
        print("Fetched Applications:", data)   
        return data.get("applications", [])
    else:
        print("Failed to fetch applications:", response.status_code, response.text)  
        return None


def download_cv(cv_url):
    """Download CV from storage"""
    response = requests.get(cv_url)
    if response.status_code == 200:
        return response.content 
    else:
        raise Exception(f"Failed to download CV: {response.text}")
