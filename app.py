from flask import Flask, render_template, request, redirect, session
import mysql.connector
import pandas as pd
import os
import torch
import cv2
from PIL import Image
import numpy as np
from transformers import AutoTokenizer
from train_model import FusionModel
from sentence_transformers import SentenceTransformer, util
from googletrans import Translator
translator = Translator()
import speech_recognition as sr
from pydub import AudioSegment
# ------------------------------------------------
# FLASK CONFIG
# ------------------------------------------------

app = Flask(__name__)
app.secret_key = "forensic_secret"

# ------------------------------------------------
# DATABASE CONNECTION
# ------------------------------------------------
print("Loading Semantic Model...")

semantic_model = SentenceTransformer('all-MiniLM-L6-v2')

db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",
    database="forensic_ai",
    charset="utf8"
)

cursor = db.cursor()



# ------------------------------------------------
# LOAD DATASET
# ------------------------------------------------

prompt_data = pd.read_csv("static/data/prompt.csv")

crime_data = pd.read_csv("static/data/crime_data.csv", engine="python", on_bad_lines="skip")


# Precompute embeddings for prompts
prompt_embeddings = semantic_model.encode(
    prompt_data["prompt"].tolist(),
    convert_to_tensor=True
)

def load_image(path):

    img = cv2.imread(path)

    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")

    return img

def prepare_display_image(hidden_path, output_folder="static/generated"):

    os.makedirs(output_folder, exist_ok=True)

    img = load_image(hidden_path)

    filename = os.path.basename(hidden_path).replace(".dat", ".jpg")

    output_path = os.path.join(output_folder, filename)

    cv2.imwrite(output_path, img)

    return "/" + output_path.replace("\\", "/")
# ------------------------------------------------
# LOAD AI MODEL
# ------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = FusionModel().to(device)

model.load_state_dict(
    torch.load("models/crime_model.pth", map_location=device)
)

model.eval()

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")


@app.route('/', methods=['GET', 'POST'])
def index():
    return render_template("index.html")

@app.route('/index', methods=['GET', 'POST'])
def index2():
    return render_template("index.html")
# ------------------------------------------------
# ADMIN LOGIN
# ------------------------------------------------

@app.route('/admin_login', methods=['GET', 'POST'])
def admin_login():

    if request.method == 'POST':

        u = request.form['username']
        p = request.form['password']

        sql = "SELECT * FROM admin WHERE username=%s AND password=%s"

        cursor.execute(sql, (u, p))

        data = cursor.fetchone()

        if data:
            session['admin'] = u
            return redirect('/admin_dashboard')

    return render_template("admin_login.html")


# ------------------------------------------------
# ADMIN DASHBOARD
# ------------------------------------------------

@app.route('/admin_dashboard')
def admin_dashboard():

    if 'admin' not in session:
        return redirect('/')

    return render_template("admin_dashboard.html")


# ------------------------------------------------
# ADD POLICE
# ------------------------------------------------

@app.route('/add_police', methods=['GET', 'POST'])
def add_police():

    if request.method == 'POST':

        data = (
            request.form['name'],
            request.form['email'],
            request.form['mobile'],
            request.form['location'],
            request.form['station'],
            request.form['police_id'],
            request.form['username'],
            request.form['password']
        )

        sql = """INSERT INTO police
        (name,email,mobile,location,station_name,police_id,username,password)
        VALUES(%s,%s,%s,%s,%s,%s,%s,%s)"""

        cursor.execute(sql, data)
        db.commit()

    return render_template("add_police.html")

# ------------------------------------------------
# VIEW POLICE STATIONS
# ------------------------------------------------

@app.route('/view_police_stations')
def view_police_stations():

    if 'admin' not in session:
        return redirect('/admin_login')

    sql = "SELECT name,station_name,location,mobile,email FROM police"

    cursor.execute(sql)

    data = cursor.fetchall()

    return render_template(
        "view.html",
        stations=data
    )

@app.route('/upload_criminal', methods=['GET','POST'])
def upload_criminal():

    if 'admin' not in session:
        return redirect('/admin_login')

    if request.method == "POST":

        file = request.files['file']

        if file.filename == "":
            return "No file selected"

        # Save file
        path = os.path.join("static/data", file.filename)
        file.save(path)

        # Read CSV
        df = pd.read_csv(path, engine="python", on_bad_lines="skip")

        for index, row in df.iterrows():

            sql = """
            INSERT INTO criminals
            (id,name,age,crime_year,crime_type,no_of_crimes,
            last_known_location,criminal_status,description,prompt,sketch_image)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """

            values = (
                row["id"],
                row["name"],
                row["age"],
                row["crime_year"],
                row["crime_type"],
                row["no_of_crimes"],
                row["last_known_location"],
                row["criminal_status"],
                row["description"],
                row["prompt"],
                row["sketch_image"]
            )

            cursor.execute(sql, values)

        db.commit()

        return "<h3>Criminal Data Uploaded Successfully</h3>"

    return render_template("upload_criminal.html")

# ------------------------------------------------
# POLICE LOGIN
# ------------------------------------------------

@app.route('/police_login', methods=['GET', 'POST'])
def police_login():

    if request.method == 'POST':

        u = request.form['username']
        p = request.form['password']

        sql = "SELECT * FROM police WHERE username=%s AND password=%s"

        cursor.execute(sql, (u, p))

        data = cursor.fetchone()

        if data:
            session['police'] = u
            return redirect('/police_dashboard')

    return render_template("police_login.html")


# ------------------------------------------------
# POLICE DASHBOARD
# ------------------------------------------------

@app.route('/police_dashboard')
def police_dashboard():

    if 'police' not in session:
        return redirect('/police_login')

    return render_template("police_dashboard.html")


# ------------------------------------------------
# VOICE INPUT PAGE
# ------------------------------------------------

@app.route('/voice_input')
def voice_input():
    return render_template("voice_input.html")

# ------------------------------------------------
# TEXT CLEANING FUNCTION
# ------------------------------------------------

def extract_keywords(text):

    stop_words = {
        "and","or","of","the","with","a","an","to","in","on","at",
        "for","from","is","was","are","were","has","have","had",
        "about","around","approximately","person","man","woman"
    }

    text = text.lower()

    # remove punctuation
    for ch in [",",".","!","?"]:
        text = text.replace(ch," ")

    words = text.split()

    keywords = [w for w in words if w not in stop_words]

    return ", ".join(keywords)

def extract_phrases(text):

    text = text.lower()

    # remove punctuation
    for ch in [".", ",", "!", "?"]:
        text = text.replace(ch, "")

    # normalize connectors
    text = text.replace(" and ", ",")
    text = text.replace(" with ", ",")
    text = text.replace(" having ", ",")
    text = text.replace(" has ", ",")

    parts = text.split(",")

    phrases = []

    for p in parts:
        p = p.strip()

        if len(p) > 2:
            phrases.append(p)

    return ", ".join(phrases)

def generate_real_face(sketch_path):

    img = cv2.imread(sketch_path)

    if img is None:
        return sketch_path

    # Convert to colorized face
    color = cv2.applyColorMap(img, cv2.COLORMAP_BONE)

    # Smooth to make it look realistic
    color = cv2.bilateralFilter(color, 9, 75, 75)

    # Save generated image
    face_path = sketch_path.replace("sketches", "generated")

    os.makedirs("static/generated", exist_ok=True)

    cv2.imwrite(face_path, color)

    return "/" + face_path.replace("\\","/")

# ------------------------------------------------
# PREDICT ROUTE
# ------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():

    import os

    # -----------------------------------------
    # GET INPUTS (TEXT + AUDIO)
    # -----------------------------------------
    user_prompt = request.form.get("prompt", "").strip()
    lang = request.form.get("lang", "en")

    audio_file = request.files.get("audio")

    print("\n========== INPUT RECEIVED ==========")

    # -----------------------------------------
    # 🎤 AUDIO → TEXT (IF AUDIO PROVIDED)
    # -----------------------------------------
    if audio_file and audio_file.filename != "":

        try:
            audio_path = os.path.join("static/uploads", audio_file.filename)

            os.makedirs("static/uploads", exist_ok=True)

            audio_file.save(audio_path)

            print("Audio uploaded:", audio_path)

            recognizer = sr.Recognizer()

            # Convert to WAV
            sound = AudioSegment.from_file(audio_path)

            wav_path = audio_path.replace(".mp3", ".wav").replace(".ogg", ".wav")

            sound.export(wav_path, format="wav")

            with sr.AudioFile(wav_path) as source:

                audio_data = recognizer.record(source)

                if lang == "ta":
                    recognized_text = recognizer.recognize_google(
                        audio_data,
                        language="ta-IN"
                    )

                elif lang == "hi":
                    recognized_text = recognizer.recognize_google(
                        audio_data,
                        language="hi-IN"
                    )

                else:
                    recognized_text = recognizer.recognize_google(
                        audio_data,
                        language="en-US"
                    )

            user_prompt = recognized_text

            print("Extracted Text from Audio:", user_prompt)

        except Exception as e:

            print("Audio Processing Error:", e)

    # -----------------------------------------
    # VALIDATION
    # -----------------------------------------
    if user_prompt == "":

        return render_template(
            "result.html",
            found=False
        )

    print("Final Input Text:", user_prompt)
    print("Language:", lang)

    # -----------------------------------------
    # 🌐 TRANSLATION
    # -----------------------------------------
    translated_prompt = user_prompt

    if lang != "en":

        try:

            translated = translator.translate(
                user_prompt,
                dest="en"
            )

            translated_prompt = translated.text

            print("Translated:", translated_prompt)

        except Exception as e:

            print("Translation Error:", e)

            translated_prompt = user_prompt

    # -----------------------------------------
    # 🔥 NORMALIZATION
    # -----------------------------------------
    text = translated_prompt.lower()

    text = text.replace("year old", "years old")
    text = text.replace("year", "years")

    # -----------------------------------------
    # GENDER FIX
    # -----------------------------------------
    if "female" in text:

        if "female around" not in text:
            text = f"female around {text}"

    elif "male" in text:

        if "male around" not in text:
            text = f"male around {text}"

    print("Normalized Text:", text)

    # -----------------------------------------
    # CLEANING
    # -----------------------------------------
    clean_prompt = extract_phrases(text)

    if len(clean_prompt.split()) < 5:

        clean_prompt += ", face, hair, eyes, nose"

    print("Final Clean Prompt:", clean_prompt)

    # -----------------------------------------
    # EMBEDDING
    # -----------------------------------------
    user_embedding = semantic_model.encode(
        clean_prompt,
        convert_to_tensor=True
    )

    # -----------------------------------------
    # SMART MATCHING
    # -----------------------------------------
    scores = util.cos_sim(
        user_embedding,
        prompt_embeddings
    )

    top_k = torch.topk(scores, k=3)

    top_indices = top_k.indices[0].tolist()

    top_scores = top_k.values[0].tolist()

    print("Top Matches:", top_indices)

    # -----------------------------------------
    # STORE RESULTS
    # -----------------------------------------
    results = []

    # -----------------------------------------
    # PROCESS TOP 3 MATCHES
    # -----------------------------------------
    for idx, score in zip(top_indices, top_scores):

        try:

            predicted_row = prompt_data.iloc[idx]

            sketch = predicted_row["sketch_image"]

            similarity = round(float(score) * 100, 2)

            print("Processing Match:", sketch)
            print("Similarity:", similarity)

            # -----------------------------------------
            # FILE HANDLING
            # -----------------------------------------
            face = sketch.replace("sketch", "face")

            sketch1 = f"static/data1/sketches/{sketch.replace('.jpg','.dat')}"

            face1 = f"static/data1/faces/{face.replace('.jpg','.dat')}"

            try:

                sketch_path = prepare_display_image(sketch1)

                face_path = prepare_display_image(face1)

            except Exception as e:

                print("Image Error:", e)

                sketch_path = ""

                face_path = ""

            # -----------------------------------------
            # DATABASE MATCH
            # -----------------------------------------
            match = crime_data[
                crime_data["sketch_image"] == sketch
            ]

            # -----------------------------------------
            # IF MATCH FOUND
            # -----------------------------------------
            if not match.empty:

                criminal = match.iloc[0]

                results.append({

                    "found": True,

                    "similarity": similarity,

                    "name": criminal["name"],

                    "age": criminal["age"],

                    "crime": criminal["crime_type"],

                    "crimes": criminal["no_of_crimes"],

                    "year": criminal["crime_year"],

                    "description": criminal["description"],

                    "sketch": sketch,

                    "sketch_img": sketch_path,

                    "colored_face": face_path

                })

            # -----------------------------------------
            # IF NO MATCH
            # -----------------------------------------
            else:

                results.append({

                    "found": False,

                    "similarity": similarity,

                    "name": "Unknown",

                    "age": "Unknown",

                    "crime": "Unknown",

                    "crimes": "Unknown",

                    "year": "Unknown",

                    "description": "No criminal data found",

                    "sketch": sketch,

                    "sketch_img": sketch_path,

                    "colored_face": face_path

                })

        except Exception as e:

            print("Processing Error:", e)

    # -----------------------------------------
    # SORT BY SIMILARITY
    # -----------------------------------------
    results = sorted(
        results,
        key=lambda x: x["similarity"],
        reverse=True
    )

    # -----------------------------------------
    # FINAL RESPONSE
    # -----------------------------------------
    return render_template(

        "result.html",

        results=results,

        user_prompt=user_prompt,

        translated_prompt=translated_prompt,

        keywords=clean_prompt
    )
    
@app.route('/logout')
def logout():

    session.pop('admin', None)  
    session.pop('police', None) 

    return redirect('/index')

if __name__ == "__main__":
    app.run(debug=True)
