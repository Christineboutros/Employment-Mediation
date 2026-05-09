import speech_recognition as sr
from tkinter import Tk
from tkinter.filedialog import askopenfilename

def transcribe_audio_file(audio_file_path: str, language: str = "en-US") -> str:
    """
    Transcribes audio from a file using Google Speech Recognition engine.
    """
    recognizer = sr.Recognizer()

    try:
        with sr.AudioFile(audio_file_path) as source:
            print(f"🎧 Listening to: {audio_file_path}")
            audio_data = recognizer.record(source)
    except FileNotFoundError:
        return "❌ Audio file not found."
    except Exception as e:
        return f"⚠️ Error loading audio file: {e}"

    try:
        print("📝 Transcribing...")
        text = recognizer.recognize_google(audio_data, language=language)
        return f"✅ Transcription:\n{text}"
    except sr.UnknownValueError:
        return "❌ Could not understand the audio."
    except sr.RequestError as e:
        return f"⚠️ API request error: {e}"

if __name__ == "__main__":
    # Open file picker dialog
    Tk().withdraw()  # Hide the main Tkinter window
    print("📂 Please select an audio file (WAV or FLAC recommended)...")
    file_path = askopenfilename(filetypes=[("Audio Files", "*.wav *.flac *.aiff *.aif *.aifc")])

    if file_path:
        print(transcribe_audio_file(file_path, language="en-US"))
    else:
        print("❌ No file selected.")
