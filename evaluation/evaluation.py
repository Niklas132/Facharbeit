import json
import re


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

def _num(s):
    """Transforms e.g. "$1,234" into 1234.0. Returns None if that fails."""
    s = s.replace(",", "").replace("$", "")
    try:
        return float(s)
    except ValueError:
        return None


def extract_answer(text, kind):
    """Extracts the final answer from free text. Returns None if nothing parseable."""
    marks = list(re.finditer(r"answer is", text, re.I))
    if not marks:
        return None
    tail = text[marks[-1].end():]

    if kind == "num":
        m = re.search(r"-?\$?\d[\d,]*\.?\d*", tail)
        if m is None:
            return None
        return _num(m.group(0).rstrip(".,"))

    if kind == "yesno":
        m = re.search(r"\b(yes|no)\b", tail, re.I)
        if m is None:
            return None
        return m.group(1).lower()

    if kind == "json":
        m = re.search(r"\{.*?\}", tail, re.S)
        if m is None:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None

    if kind == "text":
        m = re.search(r"[A-Za-z]+", tail)
        if m is None:
            return None
        return m.group(0).lower()

    raise ValueError(kind)


def is_correct(pred, truth, kind):
    """Compares the model's answer with the correct solution."""
    if pred is None:
        return False

    if kind == "num":
        return abs(pred - float(truth)) < 1e-6

    if kind == "yesno":
        return pred == str(truth).lower()

    if kind == "json":
        try:
            payer = str(pred.get("payer", "")).strip()
            date = str(pred.get("date", "")).strip()
            amount_txt = str(pred.get("amount")).replace(",", "").replace("$", "")
            amount = float(amount_txt)
        except (ValueError, TypeError, AttributeError):
            return False

        payer_ok = payer == truth["payer"]
        date_ok = date == truth["date"]
        amount_ok = abs(amount - truth["amount"]) < 1e-6
        return payer_ok and date_ok and amount_ok

    if kind == "text":
        return pred == str(truth).lower()

    raise ValueError(kind)


def truth_as_text(item):
    """Returns the truth value as a string, for writing to CSV."""
    if item["kind"] == "json":
        return json.dumps(item["truth"])
    return str(item["truth"])