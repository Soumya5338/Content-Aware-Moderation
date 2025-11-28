from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import time
import traceback

app = Flask(__name__)
CORS(app)

# ---------------- Model Loading ----------------
try:
    MODEL_NAME = "s-nlp/roberta_toxicity_classifier"

    print(f"🔹 Loading Context-Aware Toxicity Model: {MODEL_NAME} ...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model_instance = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_instance.to(device)

    print(f"✅ Model loaded successfully on {device}.")

except Exception as e:
    print(f"⚠️ Failed to load model: {e}")
    model_instance = None
    MODEL_NAME = "Loading Failed"


# ---------------- Helper Functions ----------------
def predict_toxicity(text: str):
    """Predict toxicity using RoBERTa with calibrated threshold and context adjustment."""
    if not model_instance or not text.strip():
        return "not_toxic", 0.0, []

    try:
        inputs = tokenizer(text, return_tensors="pt", truncation=True)
        outputs = model_instance(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)[0].tolist()

        toxic_prob = probs[1]
        not_toxic_prob = probs[0]
        score = toxic_prob * 100

        # ✅ Adaptive threshold
        threshold = 0.65
        # If the difference between toxic and not_toxic < 0.15, treat as neutral
        if toxic_prob - not_toxic_prob < 0.15:
            final_label = "not_toxic"
        elif toxic_prob > threshold:
            final_label = "toxic"
        else:
            final_label = "not_toxic"

        # ✅ Positive-language override
        positive_words = ["thank", "love", "great", "good", "happy", "appreciate", "nice", "fun"]
        if any(pw in text.lower() for pw in positive_words) and toxic_prob < 0.8:
            final_label = "not_toxic"

        # Top frequent words
        words = [w for w in text.lower().split() if w.isalpha()]
        word_counts = {}
        for w in words:
            word_counts[w] = word_counts.get(w, 0) + 1
        top_words = sorted(word_counts, key=word_counts.get, reverse=True)[:3]

        return final_label, round(score, 2), top_words

    except Exception as e:
        print("⚠️ Model inference failed:", e)
        traceback.print_exc()
        return "not_toxic", 0.0, []



def compute_flag_score(parent_score, reply_score, context_score):
    """Weighted combination for overall toxicity score."""
    return round((reply_score * 0.5) + (parent_score * 0.2) + (context_score * 0.3), 2)


def determine_reason_suggestion(parent_pred, reply_pred, context_pred, flag_score):
    """Generate moderation reason and suggestion."""
    if context_pred == "toxic" or reply_pred == "toxic":
        reason = "Toxicity detected in the reply or conversation context."
        suggestion = "Ask user to rephrase or remove the comment."
    elif parent_pred == "toxic":
        reason = "Parent comment is toxic but reply seems neutral."
        suggestion = "Warn about engaging in toxic discussions."
    elif flag_score > 50:
        reason = "Potential mild aggression detected."
        suggestion = "Recommend review by moderator."
    else:
        reason = "No toxicity detected."
        suggestion = "Safe to post."

    severity = "High" if flag_score > 70 else "Medium" if flag_score > 40 else "Low"
    return reason, suggestion, severity


# ---------------- Flask Routes ----------------
@app.route("/predict", methods=["POST"])
def predict():
    start_time = time.time()
    try:
        data = request.get_json(force=True)
        parent = data.get("parent", "").strip()
        reply = data.get("reply", "").strip()

        if not parent and not reply:
            return jsonify({"error": "Both parent and reply cannot be empty."}), 400

        parent_pred, parent_score, parent_words = predict_toxicity(parent)
        reply_pred, reply_score, reply_words = predict_toxicity(reply)

        combined_text = f"Parent: {parent}\nReply: {reply}"
        context_pred, context_score, _ = predict_toxicity(combined_text)

        flag_score = compute_flag_score(parent_score, reply_score, context_score)
        reason, suggestion, severity = determine_reason_suggestion(
            parent_pred, reply_pred, context_pred, flag_score
        )

        end_time = time.time()

        response = {
            "parent": parent,
            "reply": reply,
            "parent_prediction": parent_pred,
            "reply_prediction": reply_pred,
            "context_prediction": context_pred,
            "parent_score": parent_score,
            "reply_score": reply_score,
            "context_score": context_score,
            "flag_score": flag_score,
            "severity": severity,
            "reason": reason,
            "suggestion": suggestion,
            "latency_ms": round((end_time - start_time) * 1000, 2)
        }

        print("🔥 RESPONSE SENT:", response)
        return jsonify(response)

    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "error": "Prediction failed",
            "detail": str(e)
        }), 500


@app.route("/", methods=["GET"])
def home():
    return f"✅ Flask Context-Aware Toxicity API Running | Model: {MODEL_NAME}"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
