from flask import Flask, render_template, request, jsonify, send_file, session
import os
import json
import secrets
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from langdetect import detect
from deep_translator import GoogleTranslator
import cohere

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

CHAT_FOLDER = "chat_history"
os.makedirs(CHAT_FOLDER, exist_ok=True)

COHERE_API_KEY = "Hjpi1M7gMOdzBNXt938uKtJ0QOuPsfMObUI1smYW"
co = cohere.Client(COHERE_API_KEY)

# --- Helpers ---
def save_chat(filename, messages):
    """Save messages to a JSON file"""
    with open(os.path.join(CHAT_FOLDER, filename), "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)

def load_chat(filename):
    path = os.path.join(CHAT_FOLDER, filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def list_old_chats():
    chats = []
    for filename in os.listdir(CHAT_FOLDER):
        if filename.endswith(".json"):
            path = os.path.join(CHAT_FOLDER, filename)
            with open(path, "r", encoding="utf-8") as f:
                try:
                    messages = json.load(f)
                except:
                    messages = []
            
            # Derive display_name again from content
            if messages:
                first_msg = next((m["message"] for m in messages if m["role"] == "User"), "")
                if len(first_msg.strip()) <= 2:
                    display_name = "chat"
                else:
                    display_name = "".join(c for c in first_msg if c.isalnum() or c == " ").strip() or "chat"
            else:
                display_name = "chat"

            # ✅ Important: don’t deduplicate by name
            chats.append({"filename": filename, "name": display_name})
    
    return chats




def generate_chat_name(messages):
    """
    Generate unique filename for storage.
    Display name remains the same for user view.
    """
    first_msg = next((m["message"] for m in messages if m["role"] == "User"), "")

    # If message too short or empty, fallback to 'chat'
    if len(first_msg.strip()) <= 2:
        display_name = "chat"
    else:
        # Keep only letters, numbers, and spaces
        display_name = "".join(c for c in first_msg if c.isalnum() or c == " ").strip()
        if not display_name:
            display_name = "chat"

    # Always start with base filename
    filename = f"{display_name}.json"

    # Ensure uniqueness (add _1, _2, etc.)
    i = 1
    while os.path.exists(os.path.join(CHAT_FOLDER, filename)):
        filename = f"{display_name}_{i}.json"
        i += 1

    return filename, display_name


# --- Routes ---
@app.route("/")
def index():
    chats = list_old_chats()
    return render_template("index.html", chats=chats)

@app.route("/send", methods=["POST"])
def send_message():
    data = request.json
    messages = data.get("messages", [])
    user_msg = data.get("message")

    if not user_msg:
        return jsonify({"error": "No message"}), 400

    # --- Detect language ---
    try:
        user_lang = detect(user_msg)
    except:
        user_lang = "en"
    if len(user_msg.strip()) <= 2:
        user_lang = "en"

    # --- Translate user → English ---
    if user_lang != "en":
        translated_msg = GoogleTranslator(source="auto", target="en").translate(user_msg)
    else:
        translated_msg = user_msg

    # Save user message
    messages.append({"role": "User", "message": user_msg, "lang": user_lang})

    # --- Call Cohere API ---
    chat_history_for_api = [
        {"role": "User" if msg["role"] == "User" else "Chatbot", "message": msg["message"]}
        for msg in messages if "message" in msg
    ]
    response = co.chat(
        model="command-r-plus-08-2024",
        message=translated_msg,
        chat_history=chat_history_for_api
    )
    ai_msg_en = response.text

    # --- Translate AI reply → user’s language ---
    if user_lang != "en":
        ai_msg = GoogleTranslator(source="en", target=user_lang).translate(ai_msg_en)
    else:
        ai_msg = ai_msg_en

    # Save AI reply
    messages.append({"role": "AI", "message": ai_msg, "lang": user_lang})

    # --- Save chat to file ---
    filename = session.get("chat_filename")
    if not filename:
    # Create filename now that the first message exists
        filename, display_name = generate_chat_name(messages)
        session["chat_filename"] = filename
        session["chat_display_name"] = display_name
    save_chat(filename, messages)


    return jsonify({
        "reply": ai_msg,
        "messages": messages,
        "detected_lang": user_lang
    })


@app.route("/new_chat", methods=["POST"])
def new_chat():
    current_filename = session.get("chat_filename")
    display_name = ""
    filename = None
    messages = None
    
    if current_filename:
        messages = load_chat(current_filename)
        if messages:
            # Rename the current chat with readable name if it has messages
            filename, display_name = generate_chat_name(messages)
            os.rename(os.path.join(CHAT_FOLDER, current_filename),
                      os.path.join(CHAT_FOLDER, filename))

            # 🔥 Add to chats.json (always TOP of list)
        if os.path.exists("chats.json"):
            with open("chats.json", "r", encoding="utf-8") as f:
                chats = json.load(f)
        else:
            chats = []

# ✅ Add new chat at the top
        chats.append({"name": display_name, "filename": filename})
        with open("chats.json", "w", encoding="utf-8") as f:
            json.dump(chats, f, indent=4)


    else:
            # Delete empty file if exists
        path = os.path.join(CHAT_FOLDER, current_filename)
        if os.path.exists(path):
            os.remove(path)
    
    # Clear session for new chat
    session.pop("chat_filename", None)
    session.pop("chat_display_name", None)
    
    # Return new chat info + old chat info for immediate display
    return jsonify({
        "messages": [],  # new chat is empty
        "old_chat": {"filename": filename if messages else None,
                     "name": display_name if messages else None}
    })




@app.route("/load_chat/<filename>", methods=["GET"])
def load_old_chat(filename):
    messages = load_chat(filename)
    session["chat_filename"] = filename  # continue using the same file
    return jsonify({
        "messages": messages,
        "old_chat": {"filename": filename, "name": filename[:-5]}  # remove .json
    })
@app.route("/get_chats")
def get_chats():
    if os.path.exists("chats.json"):
        with open("chats.json", "r", encoding="utf-8") as f:
            chats = json.load(f)
    else:
        chats = []

    # 🚫 Don’t reorder! Just return as-is
    return jsonify(chats)



@app.route("/delete_chat/<filename>", methods=["DELETE"])
def delete_chat(filename):
    path = os.path.join(CHAT_FOLDER, filename)
    if os.path.exists(path):
        os.remove(path)
        return jsonify({"success": True})
    return jsonify({"success": False})

# --- Download as TXT ---
@app.route("/download/txt")
def download_txt():
    filename = session.get("chat_filename")
    if not filename or not os.path.exists(os.path.join(CHAT_FOLDER, filename)):
        return "No chat history found", 404

    messages = load_chat(filename)
    txt_path = os.path.join(CHAT_FOLDER, f"{filename}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for msg in messages:
            f.write(f"{msg['role']}: {msg['message']}\n")
    return send_file(txt_path, as_attachment=True)

# --- Download as PDF ---
@app.route("/download/pdf")
def download_pdf():
    filename = session.get("chat_filename")
    if not filename or not os.path.exists(os.path.join(CHAT_FOLDER, filename)):
        return "No chat history found", 404

    messages = load_chat(filename)
    pdf_path = os.path.join(CHAT_FOLDER, f"{filename}.pdf")
    c = canvas.Canvas(pdf_path, pagesize=letter)
    width, height = letter
    y = height - 40

    for msg in messages:
        text = f"{msg['role']}: {msg['message']}"
        c.drawString(40, y, text)
        y -= 20
        if y < 40:
            c.showPage()
            y = height - 40

    c.save()
    return send_file(pdf_path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
