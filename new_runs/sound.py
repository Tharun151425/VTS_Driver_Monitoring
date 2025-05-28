import os
import time

def speak(text):
    os.system(f'espeak "{text}"')

def main():
    status = True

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
