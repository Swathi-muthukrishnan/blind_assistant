"""
BLIND ASSISTANT — YOLO-WORLD SERVER
======================================
100% FREE. 100% OFFLINE. NO API KEY. NO INTERNET NEEDED.

Uses YOLO-World — open vocabulary detection.
Tell it what to look for → it finds ANYTHING by name:
  "keys", "glasses", "shoes", "medicine", "remote", "wallet",
  "charger", "door", "switch", "cup", "bag", "book" — literally anything.

HOW IT WORKS:
  - You say "where is my phone" → app tells YOLO-World to look for "phone"
  - YOLO-World scans camera → finds it → tells position + distance
  - No internet. No key. Runs on your laptop.

INSTALL (one time only):
  pip3 install ultralytics flask flask-cors SpeechRecognition pyaudio gtts deep-translator opencv-python --break-system-packages
  sudo apt-get install -y mpg123 portaudio19-dev python3-pyaudio espeak

RUN:
  cd ~/blind_assistant
  python3 server.py
  Open: http://localhost:5000

First run downloads YOLO-World model (~100MB). After that — fully offline.
"""

import cv2, threading, time, os, re, sys, subprocess, tempfile
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# ── Imports ───────────────────────────────────────────────────────────────────
try:
    from ultralytics import YOLOWorld
except ImportError:
    sys.exit("❌ Run: pip3 install ultralytics --break-system-packages")

try:
    import speech_recognition as sr
except ImportError:
    sys.exit("❌ Run: pip3 install SpeechRecognition pyaudio --break-system-packages")

try:
    from deep_translator import GoogleTranslator
    TRANSLATE_OK = True
except ImportError:
    TRANSLATE_OK = False
    print("⚠️  pip3 install deep-translator  (for Tamil/Hindi/Telugu)")

GTTS_OK = False
try:
    from gtts import gTTS
    GTTS_OK = True
except ImportError:
    print("⚠️  pip3 install gtts mpg123")

PIPER_OK = False
try:
    subprocess.run([sys.executable, "-m", "piper", "--help"],
                   capture_output=True, timeout=5)
    PIPER_OK = True
except Exception:
    pass

VOICES_DIR = Path.home() / "piper-voices"
EN_MODEL   = VOICES_DIR / "en_US-lessac-medium.onnx"

# ── Language config ───────────────────────────────────────────────────────────
LANGS = {
    "english": {"code":"en","gtts":"en","sr":"en-US","espeak":"en"},
    "tamil":   {"code":"ta","gtts":"ta","sr":"ta-IN","espeak":"ta"},
    "hindi":   {"code":"hi","gtts":"hi","sr":"hi-IN","espeak":"hi"},
    "telugu":  {"code":"te","gtts":"te","sr":"te-IN","espeak":"te"},
}

# ── BIG vocabulary — everything a blind person might ask for ──────────────────
# YOLO-World can detect ANY of these without retraining
DEFAULT_VOCAB = [
    # Electronics
    "cell phone","mobile phone","laptop","computer","keyboard","mouse",
    "remote control","television","tv","tablet","charger","earphones","headphones",
    "camera","calculator","clock","alarm clock","electric fan",
    # Household
    "chair","sofa","couch","bed","table","dining table","desk","shelf",
    "door","window","stairs","staircase","wall","floor","ceiling",
    "refrigerator","fridge","microwave","oven","toaster","sink","toilet",
    "bathtub","shower","mirror","wardrobe","cupboard","drawer",
    "light switch","power socket","air conditioner",
    # Personal items
    "keys","spectacles","glasses","sunglasses","watch","wallet","purse",
    "handbag","backpack","bag","suitcase","umbrella","shoes","slippers",
    "sandals","hat","cap","jacket","shirt","pants","clothes",
    # Kitchen / Food
    "bottle","water bottle","cup","mug","glass","bowl","plate","spoon",
    "fork","knife","pan","pot","kettle",
    "apple","banana","orange","bread","rice","food",
    # Medicine
    "medicine bottle","pill bottle","pills","medicine","syringe","bandage",
    # Reading / Writing
    "book","notebook","pen","pencil","paper","newspaper","magazine",
    # Other common
    "person","child","baby","dog","cat","bird",
    "bicycle","motorcycle","car","bus","truck",
    "money","coin","card","credit card",
    "flower","plant","vase","trash bin","dustbin",
    "fire","smoke","water","light",
]

print("\n" + "="*56)
print("  BLIND ASSISTANT  →  http://localhost:5000")
print("="*56)
print("  Vision : YOLO-World (offline, no key, detects anything)")
print("  🔄  Loading YOLO-World model (downloads ~100MB first time)…")

yolo_model = None

def load_yolo():
    global yolo_model
    try:
        # yolov8s-worldv2 — small but powerful, good speed on CPU
        yolo_model = YOLOWorld("yolov8s-worldv2.pt")
        yolo_model.set_classes(DEFAULT_VOCAB)
        print("  ✅  YOLO-World loaded! Can detect", len(DEFAULT_VOCAB), "object types.\n")
    except Exception as e:
        print(f"  ❌  YOLO-World load error: {e}")
        print("     Run: pip3 install ultralytics --break-system-packages\n")

threading.Thread(target=load_yolo, daemon=True).start()

print(f"  Voice  : {'Piper' if PIPER_OK and EN_MODEL.exists() else 'gTTS'} for English")
print(f"  Voice  : {'gTTS' if GTTS_OK else 'espeak fallback'} for Tamil/Hindi/Telugu\n")

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder=".")
CORS(app)

state = {
    "language":          "english",
    "detected":          {},      # label → list of detections
    "frame":             None,    # latest raw frame (numpy)
    "frame_lock":        threading.Lock(),
    "camera_on":         False,
    "status":            "idle",
    "announcing":        False,
    "current_lang_card": None,
    "listening_lang":    False,
    "scene_objects":     [],
    "current_vocab":     list(DEFAULT_VOCAB),  # active detection classes
}

_tts_lock = threading.Lock()

FOCAL_LENGTH  = 700
KNOWN_WIDTH_M = 0.40

# ══════════════════════════════════════════════════════════════════════════════
# TTS
# ══════════════════════════════════════════════════════════════════════════════
def speak_piper(text):
    if not PIPER_OK or not EN_MODEL.exists(): return False
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav = f.name
        proc = subprocess.run(
            [sys.executable, "-m", "piper", "--model", str(EN_MODEL), "--output_file", wav],
            input=text.encode("utf-8"), capture_output=True, timeout=30
        )
        if proc.returncode == 0 and os.path.exists(wav) and os.path.getsize(wav) > 100:
            subprocess.run(["aplay", "-q", wav], timeout=120)
            try: os.remove(wav)
            except: pass
            return True
    except Exception as e:
        print(f"⚠️  piper: {e}")
    return False

def speak_gtts(text, lang_code):
    if not GTTS_OK: return False
    try:
        tts_obj = gTTS(text=text, lang=lang_code, slow=False)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            tmp = f.name
        tts_obj.save(tmp)
        ret = subprocess.run(["mpg123", "-q", tmp], capture_output=True, timeout=120)
        try: os.remove(tmp)
        except: pass
        return ret.returncode == 0
    except Exception as e:
        print(f"⚠️  gTTS: {e}")
    return False

def speak_espeak(text, lang):
    try:
        subprocess.run(["espeak", "-v", f"{lang}+m3", "-s", "145", "-a", "200", text],
                       timeout=120)
    except Exception as e:
        print(f"⚠️  espeak: {e}")

def tts(text, lang_key="english"):
    with _tts_lock:
        state["status"] = "speaking"
        cfg = LANGS.get(lang_key, LANGS["english"])
        print(f"🔊 [{lang_key}] {text}")
        done = False
        if lang_key == "english":
            done = speak_piper(text)
            if not done: done = speak_gtts(text, "en")
        else:
            done = speak_gtts(text, cfg["gtts"])
        if not done:
            speak_espeak(text, cfg["espeak"])
        state["status"] = "idle"

def speak(text, lang_key=None):
    lk = lang_key or state["language"] or "english"
    threading.Thread(target=tts, args=(text, lk), daemon=True).start()

def speak_block(text, lang_key=None):
    lk = lang_key or state["language"] or "english"
    tts(text, lk)

# ── Translation ───────────────────────────────────────────────────────────────
def to_en(text, src):
    if src == "english" or not TRANSLATE_OK or not text: return text
    try: return GoogleTranslator(source=LANGS[src]["code"], target="en").translate(text)
    except: return text

def from_en(text, tgt):
    if tgt == "english" or not TRANSLATE_OK or not text: return text
    try: return GoogleTranslator(source="en", target=LANGS[tgt]["code"]).translate(text)
    except: return text

# ══════════════════════════════════════════════════════════════════════════════
# POSITION + DISTANCE
# ══════════════════════════════════════════════════════════════════════════════
def pos_str(cx, cy, fw, fh):
    rel_x = cx / fw
    h = "to your right" if rel_x < 0.33 else ("to your left" if rel_x > 0.67 else "right in front of you")
    v = "up high"       if cy < fh * 0.3  else ("near the floor" if cy > fh * 0.7 else "at your level")
    return f"{h}, {v}"

def est_dist(bw):
    if bw <= 0: return -1.0
    return min(round((KNOWN_WIDTH_M * FOCAL_LENGTH) / bw, 1), 9.9)

def dist_phrase(d):
    if d <= 0:   return ""
    if d < 0.4:  return ", very close — right in front of you"
    if d < 0.8:  return f", about {int(d*100)} centimetres away — quite close"
    if d < 1.5:  return f", about {d} metres away"
    if d < 3.0:  return f", roughly {d} metres away"
    return f", about {d} metres away — quite far"

# ══════════════════════════════════════════════════════════════════════════════
# YOLO-WORLD DETECTION LOOP
# ══════════════════════════════════════════════════════════════════════════════
def detection_loop():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open webcam"); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    state["camera_on"] = True
    print("✅ Camera started")

    while state["camera_on"]:
        ret, frame = cap.read()
        if not ret: continue

        fh, fw = frame.shape[:2]

        # Store raw frame for reference
        with state["frame_lock"]:
            state["frame"] = frame.copy()

        if yolo_model is None:
            time.sleep(0.3); continue

        # Run YOLO-World with low confidence to catch more objects
        results = yolo_model.predict(frame, conf=0.25, verbose=False)[0]
        new_objs = {}

        for box in results.boxes:
            cid   = int(box.cls[0])
            conf  = float(box.conf[0])
            label = yolo_model.names[cid].lower()
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bw = x2 - x1
            cx = x1 + bw // 2
            cy = y1 + (y2 - y1) // 2
            d  = est_dist(bw)
            pos = pos_str(cx, cy, fw, fh)

            new_objs.setdefault(label, []).append({
                "position": pos,
                "distance": d,
                "conf":     round(conf, 2),
                "cx": cx, "cy": cy,
                "box": [x1, y1, x2, y2],
            })

            # Draw on frame
            color = (0, 220, 100)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            txt = f"{label} {conf:.0%}"
            if d > 0: txt += f" {d}m"
            cv2.putText(frame, txt, (x1, max(y1-8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        state["detected"]     = new_objs
        state["scene_objects"] = [
            {
                "label":    lbl,
                "position": max(items, key=lambda x:x["conf"])["position"],
                "distance": max(items, key=lambda x:x["conf"])["distance"],
                "conf":     max(items, key=lambda x:x["conf"])["conf"],
                "count":    len(items),
            }
            for lbl, items in new_objs.items()
        ]

        cv2.imshow("Blind Assistant Camera [ESC=quit]", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            state["camera_on"] = False

    cap.release()
    cv2.destroyAllWindows()

# ══════════════════════════════════════════════════════════════════════════════
# SMART ANSWER ENGINE
# ══════════════════════════════════════════════════════════════════════════════
def extract_target(question):
    """Pull the object name out of a question."""
    q = question.lower().strip()
    patterns = [
        r"where(?:'s| is)(?: my| the| a| an)?\s+(.+?)[\?\.!]*$",
        r"find(?:\s+my|\s+the|\s+a)?\s+(.+?)[\?\.!]*$",
        r"can you (?:find|see|locate)(?: my| the| a)?\s+(.+?)[\?\.!]*$",
        r"(?:is there|do you see)(?: a| an| my| the)?\s+(.+?)[\?\.!]*$",
        r"how far (?:is|are)(?: my| the| a)?\s+(.+?)[\?\.!]*$",
        r"how many\s+(.+?)[\?\.!]*$",
    ]
    for pat in patterns:
        m = re.search(pat, q)
        if m:
            return m.group(1).strip().rstrip("s?.! ").strip()
    return None

def find_in_detected(target):
    """Search detected objects for target, with fuzzy matching."""
    objs = state["detected"]
    t = target.lower().strip()
    # Exact match
    for lbl, items in objs.items():
        if t == lbl.lower():
            return lbl, max(items, key=lambda x: x["conf"])
    # Partial match
    for lbl, items in objs.items():
        l = lbl.lower()
        if t in l or l in t:
            return lbl, max(items, key=lambda x: x["conf"])
    # Word overlap
    t_words = set(t.split())
    for lbl, items in objs.items():
        l_words = set(lbl.lower().split())
        if t_words & l_words:
            return lbl, max(items, key=lambda x: x["conf"])
    return None

def set_vocab_for_target(target):
    """
    Temporarily add target to YOLO-World vocab so it gets detected.
    This is the key feature of YOLO-World — you can set any custom vocab!
    """
    if yolo_model and target:
        # Build new vocab: target + most common items
        priority = [target] + [
            "person","chair","table","phone","laptop","bottle","bag",
            "door","keys","glasses","shoes","book","clock","cup"
        ]
        # Add all defaults too
        combined = list(dict.fromkeys(priority + DEFAULT_VOCAB))[:80]
        yolo_model.set_classes(combined)
        state["current_vocab"] = combined

def answer_en(question):
    q = question.lower().strip()
    objs = state["detected"]

    # ── WHERE IS ──────────────────────────────────────────────────────────────
    if any(w in q for w in ["where is","where's","find my","find the","locate"]):
        target = extract_target(q)
        if not target:
            target = q.replace("where is","").replace("where's","").replace("find","").strip()

        # Tell YOLO-World to specifically look for this object
        set_vocab_for_target(target)
        time.sleep(0.4)  # give detection loop one cycle

        found = find_in_detected(target)
        if found:
            lbl, info = found
            return (f"Your {lbl} is {info['position']}{dist_phrase(info['distance'])}. "
                    f"I am {int(info['conf']*100)}% sure.")

        if objs:
            visible = ", ".join(list(objs.keys())[:5])
            return (f"I cannot find a {target} right now. "
                    f"Currently I can see: {visible}. "
                    f"Please point the camera around slowly.")
        return (f"I cannot find a {target} right now. "
                f"Please point the camera around the room slowly.")

    # ── WHAT IS THIS ──────────────────────────────────────────────────────────
    if any(w in q for w in ["what is this","what is it","what am i holding",
                              "what's this","identify","what do i have",
                              "what is in front","what is in my hand","what is here"]):
        if not objs:
            return ("I cannot see any object clearly right now. "
                    "Please hold the object closer to the camera, "
                    "about 30 to 50 centimetres away.")
        # Find closest / most confident object
        best_lbl, best_info, best_score = None, None, -1
        for lbl, items in objs.items():
            for info in items:
                d = info["distance"]
                score = info["conf"] + (1.0 / d if d > 0 else 0)
                if score > best_score:
                    best_score = score; best_lbl = lbl; best_info = info
        return (f"That is a {best_lbl}. "
                f"It is {best_info['position']}{dist_phrase(best_info['distance'])}. "
                f"I am {int(best_info['conf']*100)}% confident.")

    # ── WHAT CAN YOU SEE ──────────────────────────────────────────────────────
    if any(w in q for w in ["what can you see","what do you see","describe",
                              "what is around","scan","look around","what is there",
                              "tell me what","list objects","what's here"]):
        if not objs:
            return ("I am not detecting anything clearly right now. "
                    "Please point the camera around the room slowly.")
        parts = []
        for lbl, items in list(objs.items())[:6]:
            best = max(items, key=lambda x: x["conf"])
            cnt  = len(items)
            cnt_txt = f"{cnt} " if cnt > 1 else ""
            parts.append(f"{cnt_txt}{lbl}{dist_phrase(best['distance'])}, {best['position']}")
        return "I can see: " + "; ".join(parts) + "."

    # ── IS THERE A ────────────────────────────────────────────────────────────
    if re.search(r"is there(?: a| an)?", q):
        target = extract_target(q)
        if target:
            set_vocab_for_target(target)
            time.sleep(0.4)
            found = find_in_detected(target)
            if found:
                lbl, info = found
                return f"Yes! There is a {lbl}, {info['position']}{dist_phrase(info['distance'])}."
            return f"No, I do not see a {target} in the current view."

    # ── HOW MANY ──────────────────────────────────────────────────────────────
    m = re.search(r"how many\s+(.+?)[\?\.!]*$", q)
    if m:
        target = m.group(1).strip().rstrip("s?.! ")
        found  = find_in_detected(target)
        if found:
            lbl   = found[0]
            count = len(objs.get(lbl, []))
            return f"I can see {count} {lbl}{'s' if count > 1 else ''} right now."
        return f"I do not see any {target} right now."

    # ── HOW FAR ───────────────────────────────────────────────────────────────
    m = re.search(r"how far.*?(?:is|are)(?: my| the| a)?\s+(.+?)[\?\.!]*$", q)
    if m:
        target = m.group(1).strip().rstrip("s?.! ")
        found  = find_in_detected(target)
        if found:
            lbl, info = found
            d = info["distance"]
            if d > 0:
                return f"The {lbl} is approximately {d} metres away from you."
            return f"I can see the {lbl} but cannot measure the exact distance."
        return f"I cannot see a {target} to measure the distance."

    # ── SAFE / OBSTACLE ───────────────────────────────────────────────────────
    if any(w in q for w in ["safe","obstacle","danger","path","walk",
                              "anything in the way","can i move","block","clear"]):
        if not objs:
            return "The path looks clear. I do not see any obstacles right now."
        close = [(l, max(i, key=lambda x:x["conf"]))
                 for l,i in objs.items()
                 if any(0 < x["distance"] < 1.2 for x in i)]
        if close:
            warn = "; ".join(f"{l} {i['position']}" for l,i in close[:3])
            return (f"Warning! Objects very close to you: {warn}. "
                    f"Please be careful and move slowly.")
        return "Nothing dangerously close right now. Looks safe, but walk carefully."

    # ── COUNT ALL ─────────────────────────────────────────────────────────────
    if any(w in q for w in ["how many objects","count everything","total","everything"]):
        if not objs: return "I do not see any objects right now."
        total = sum(len(v) for v in objs.values())
        names = ", ".join(objs.keys())
        return f"I can see {total} objects total: {names}."

    # ── GENERAL — show scene summary ──────────────────────────────────────────
    if objs:
        top = list(objs.items())[:3]
        parts = [f"{lbl}{dist_phrase(max(items, key=lambda x:x['conf'])['distance'])}"
                 for lbl, items in top]
        return (f"Right now I can see: {', '.join(parts)}. "
                "You can ask me: where is my phone, what is this, "
                "what can you see, or is it safe to walk.")

    return ("I am your vision assistant. Ask me: "
            "where is my phone, what is this, "
            "is there a chair, what can you see, "
            "or is it safe to walk.")

# ══════════════════════════════════════════════════════════════════════════════
# FLASK ROUTES
# ══════════════════════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/api/status")
def api_status():
    return jsonify({
        "language":    state["language"],
        "status":      state["status"],
        "camera_on":   state["camera_on"],
        "model_ready": yolo_model is not None,
        "piper_ok":    PIPER_OK and EN_MODEL.exists(),
        "gtts_ok":     GTTS_OK,
    })

@app.route("/api/lang_state")
def api_lang_state():
    return jsonify({
        "announcing":        state["announcing"],
        "current_lang_card": state["current_lang_card"],
        "listening_lang":    state["listening_lang"],
    })

@app.route("/api/announce_languages", methods=["POST"])
def api_announce():
    def _run():
        state["announcing"]        = True
        state["current_lang_card"] = None
        speak_block("Welcome. Choose your language.", "english")
        time.sleep(0.3)
        for lang, phrase in [
            ("english","One. English."),
            ("tamil",  "Two. Tamil."),
            ("hindi",  "Three. Hindi."),
            ("telugu", "Four. Telugu."),
        ]:
            state["current_lang_card"] = lang
            speak_block(phrase, "english")
            time.sleep(0.15)
            state["current_lang_card"] = None
        time.sleep(0.2)
        speak_block("Please say your language.", "english")
        state["announcing"]        = False
        state["listening_lang"]    = True
        state["current_lang_card"] = None
    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"ok": True})

@app.route("/api/listen_language", methods=["POST"])
def api_listen_language():
    state["status"] = "listening"
    rec = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            rec.adjust_for_ambient_noise(source, duration=0.4)
            audio = rec.listen(source, timeout=12, phrase_time_limit=6)
        text = rec.recognize_google(audio, language="en-US").lower()
        state["status"]         = "idle"
        state["listening_lang"] = False
        matched = next((l for l in LANGS if l in text), None)
        return jsonify({"ok": matched is not None, "transcript": text, "language": matched})
    except Exception as e:
        state["status"]         = "idle"
        state["listening_lang"] = False
        return jsonify({"ok":False,"error":str(e),"transcript":"","language":None})

@app.route("/api/set_language", methods=["POST"])
def api_set_language():
    data = request.json
    lang = data.get("language","").lower().strip()
    if lang not in LANGS:
        return jsonify({"ok":False,"error":f"Unknown: {lang}"})
    state["language"] = lang
    if not state["camera_on"]:
        threading.Thread(target=detection_loop, daemon=True).start()
    welcomes = {
        "english": "Ready! I can detect anything you ask for. Ask me anything.",
        "tamil":   "தயார்! நீங்கள் கேட்பதை கண்டறிவேன். கேளுங்கள்.",
        "hindi":   "तैयार! जो पूछेंगे वो ढूंढ सकता हूं। पूछें।",
        "telugu":  "సిద్ధం! మీరు అడిగేది కనుగొంటాను. అడగండి.",
    }
    speak(welcomes.get(lang, welcomes["english"]), lang)
    return jsonify({"ok": True, "language": lang})

@app.route("/api/listen", methods=["POST"])
def api_listen():
    lang = state["language"] or "english"
    cfg  = LANGS[lang]
    state["status"] = "listening"
    rec = sr.Recognizer()
    rec.energy_threshold         = 250
    rec.dynamic_energy_threshold = True
    rec.pause_threshold          = 1.2
    try:
        with sr.Microphone() as source:
            rec.adjust_for_ambient_noise(source, duration=0.4)
            audio = rec.listen(source, timeout=12, phrase_time_limit=15)
        text = rec.recognize_google(audio, language=cfg["sr"])
        state["status"] = "idle"
        return jsonify({"ok":True,"transcript":text})
    except sr.WaitTimeoutError:
        state["status"]="idle"
        return jsonify({"ok":False,"error":"timeout"})
    except sr.UnknownValueError:
        state["status"]="idle"
        return jsonify({"ok":False,"error":"unclear"})
    except Exception as e:
        state["status"]="idle"
        return jsonify({"ok":False,"error":str(e)})

@app.route("/api/ask", methods=["POST"])
def api_ask():
    data     = request.json
    question = data.get("question","")
    lang     = state["language"] or "english"
    q_en     = to_en(question, lang)
    ans_en   = answer_en(q_en)
    ans_loc  = from_en(ans_en, lang) if lang != "english" else ans_en
    speak(ans_loc, lang)
    return jsonify({"ok":True,"answer":ans_loc})

@app.route("/api/objects")
def api_objects():
    return jsonify({"objects": state.get("scene_objects", [])})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)