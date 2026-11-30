from flask import Flask

app = Flask(__name__)

@app.route('/')
def home():
    return "<h1>ds6021: Pitch prediction</h1>"
