from RPLCD.gpio import CharLCD
import RPi.GPIO as GPIO
import time

# LCD setup (adjust pins if you use different GPIOs)
lcd = CharLCD(cols=16, rows=2, pin_rs=26, pin_e=19, pins_data=[13, 6, 5, 11],
              numbering_mode=GPIO.BCM)

messages = ["DRIVER AWAKE", "DRIVER DISTRACTED", "DRIVER YAWNING"]

try:
    while True:
        for msg in messages:
            lcd.clear()
            lcd.write_string(msg)
            time.sleep(5)
except KeyboardInterrupt:
    pass
finally:
    lcd.clear()
    GPIO.cleanup()
