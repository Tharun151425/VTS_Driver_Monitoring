from gpiozero import LED
from time import sleep

led = LED(17)  # GPIO 17

try:
    while True:
        led.on()
        print("LED ON")
        sleep(1)
        led.off()
        print("LED OFF")
        sleep(1)
except KeyboardInterrupt:
    print("Exiting...")
