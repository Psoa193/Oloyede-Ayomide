from flask import Flask, render_template, request, redirect, url_for, session
from transformers import MarianMTModel, MarianTokenizer

app = Flask(__name__)
app.secret_key = "eng_yor_secret"

# Load English → Yoruba model
model_name = "Helsinki-NLP/opus-mt-en-yo"
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)

# Dummy login users
users = {"MAT001": "poly123", "MAT002": "poly456"}

@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        matric = request.form["matric"]
        password = request.form["password"]
        if matric in users and users[matric] == password:
            session["matric"] = matric
            return redirect(url_for("dashboard"))
        else:
            return render_template("login.html", error="Invalid login")
    return render_template("login.html")

@app.route("/dashboard")
def dashboard():
    if "matric" not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html", matric=session["matric"])

@app.route("/translate", methods=["GET", "POST"])
def translate():
    if "matric" not in session:
        return redirect(url_for("login"))

    yoruba_text = ""
    if request.method == "POST":
        text = request.form["english"]
        tokens = tokenizer(text, return_tensors="pt", padding=True)
        translation = model.generate(**tokens)
        yoruba_text = tokenizer.decode(translation[0], skip_special_tokens=True)

    return render_template("translate.html", result=yoruba_text)

@app.route("/logout")
def logout():
    session.pop("matric", None)
    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(debug=True)
