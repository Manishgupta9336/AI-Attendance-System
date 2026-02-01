from flask import Flask, render_template
import pandas as pd

app = Flask(__name__)

@app.route("/")
def index():
    try:
        df = pd.read_csv("attendance_record/attendance.csv")
        records = df.to_dict(orient="records")
    except:
        records = []

    return render_template("index.html", records=records)

if __name__ == "__main__":
    app.run(debug=True)
