# import pyttsx3
# engine = pyttsx3.init()
# engine.say("Hello from Raspberry Pi")
# engine.runAndWait()


import pyttsx3
import time

# Initialize text-to-speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)    # Optional: Set speaking rate
engine.setProperty('volume', 1.0)  # Optional: Set max volume

def speak(text):
    print(text)  # Print to console
    engine.say(text)
    engine.runAndWait()

def main():
    status = True  # True = awake, False = sleep

    try:
        while True:
            if status:
                speak("    Driver awake")
            else:
                speak("    Driver sleep")
            status = not status
            time.sleep(1)

    except KeyboardInterrupt:
        print("\nStopped by user.")

if __name__ == "__main__":
    main()

