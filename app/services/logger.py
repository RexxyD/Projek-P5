from datetime import datetime

def app_log(msg):
    with open("app_log.txt", "a") as f:
        f.write(f"[{datetime.now()}] {msg}\n")
