from flask import Flask, render_template
import pandas as pd
import subprocess

app = Flask(__name__)

@app.route("/")
def index():
    try:
        df = pd.read_csv("attendance.csv")
        records = df.to_dict(orient="records")
    except:
        records = []

    return render_template("index.html", records=records)


# Start camera from web
@app.route("/start")
def start():
    subprocess.Popen(["python", "recognize_attendance.py"])
    return "Camera Started!"


if __name__ == "__main__":
    app.run(debug=True)