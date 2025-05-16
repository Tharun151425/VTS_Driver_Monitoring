import pyttsx3
import time

engine = pyttsx3.init()

def speak(text):
    engine.say(text)
    engine.runAndWait()

def main():
    status = True

    try:
        while True:
            if status:
                speak("Driver awake")
            else:
                speak("Driver sleep")
            status = not status
            time.sleep(5)

    except KeyboardInterrupt:
        print("\nStopped by user.")

if __name__ == "__main__":
    main()
