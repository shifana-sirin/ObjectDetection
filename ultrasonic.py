import RPi.GPIO as GPIO
import time

# GPIO pin numbers
TRIG = 23
ECHO = 24

GPIO.setmode(GPIO.BCM)
GPIO.setup(TRIG, GPIO.OUT)
GPIO.setup(ECHO, GPIO.IN)

def distance():
    # Send 10us pulse to TRIG
    GPIO.output(TRIG, True)
    time.sleep(0.00001)  
    GPIO.output(TRIG, False)

    start_time = time.time()
    stop_time = time.time()

    # Wait for echo to go high
    while GPIO.input(ECHO) == 0:
        start_time = time.time()

    # Wait for echo to go low
    while GPIO.input(ECHO) == 1:
        stop_time = time.time()

    # Time difference
    time_elapsed = stop_time - start_time

    # Speed of sound = 34300 cm/sec
    distance = (time_elapsed * 34300) / 2

    return distance


try:
    while True:
        dist = distance()
        print(f"Distance: {dist:.2f} cm")
        time.sleep(1)

except KeyboardInterrupt:
    print("Measurement stopped")
    GPIO.cleanup()
