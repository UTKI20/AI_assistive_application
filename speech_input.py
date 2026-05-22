import sounddevice as sd
from scipy.io.wavfile import write
import speech_recognition as sr


def get_voice_command():
    fs = 16000
    duration = 7

    print("Listening...")
    recording = sd.rec(
        int(duration * fs),
        samplerate=fs,
        channels=1,
        dtype='int16'
    )
    sd.wait()

    write("temp_command.wav", fs, recording)

    recognizer = sr.Recognizer()

    with sr.AudioFile("temp_command.wav") as source:
        audio = recognizer.record(source)

    try:
        text = recognizer.recognize_google(audio)
        return text
    except sr.UnknownValueError:
        return "Could not understand speech"