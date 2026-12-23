import random

FIRST = ["Ka", "Sherrie", "Jamey", "Teressa", "Maybelle", "Shalonda", "Millicent", "Conception",
         "Sal", "Raymond", "Kristian", "Inga", "Elanor", "Ryan", "Shaunda", "Andree", "Audrie",
         "Dallas", "Phoebe", "Osvaldo", "Waldo", "Daniel", "Amy", "Elon", "Larry", "Sergey",
         "Bill", "Marta", "Jonas", "Lena", "Omar", "Priya", "Tomas", "Greta", "Nils", "Ayla"]
LAST = ["Brown", "Schmidt", "Friedman", "Musk", "Page", "Brin", "Gates", "Miller", "Nguyen",
        "Garcia", "Kowalski", "Rossi", "Larsen", "Okafor", "Tanaka", "Weber", "Fischer",
        "Hughes", "Moreau", "Santos", "Novak", "Lindqvist", "Haddad", "Becker"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

def gen_letters(n: int, seed: int, words: int = 2) -> list[dict]:
    """Erzeugt n Aufgaben: letzte Buchstaben der Woerter aneinanderhaengen (Wei et al. Abschn. 5)."""
    rng = random.Random(seed)
    items = []
    seen = set()
    tries = 0

    while len(items) < n:
        tries += 1
        if tries > 100 * n:
            raise ValueError(f"There are not enough unique questions for {n} tasks with {words} words.")
        i = len(items)

        ws = [rng.choice(FIRST + LAST) for _ in range(words)]
        full = " ".join(ws)
        question = f'Take the last letters of the words in "{full}" and concatenate them.'

        if question in seen:
            continue
        seen.add(question)

        truth = "".join(w[-1].lower() for w in ws)
        cot = ' '.join(f'The last letter of "{w}" is "{w[-1].lower()}".' for w in ws) + f' Concatenating them is "{truth}".'

        items.append({
            "id": f"letters{words}_{seed}_{i}",
            "task": f"letters{words}",
            "kind": "text",
            "question": question,
            "truth": truth,
            "cot": cot,
        })
    return items

def gen_extract(n, seed):
    """Saetze mit Zahler, Datum, Betrag. Datum und Betrag muessen normalisiert werden."""
    rng = random.Random(seed)
    items = []
    seen = set()
    tries = 0

    while len(items) < n:
        # Check for too many tries, in case there are not enough unique questions
        tries += 1
        if tries > 100 * n:
            raise ValueError(f"There are not enough unique questions for {n} tasks.")
        i = len(items)

        # Persons
        payer, payee = rng.sample(FIRST, 2)
        payer_full = f"{payer} {rng.choice(LAST)}"
        payee_full = f"{payee} {rng.choice(LAST)}"

        # Date
        y = rng.randint(2019, 2025)
        m = rng.randint(1, 12)
        d = rng.randint(1, 28)

        small = rng.randint(20, 999)
        large = rng.randint(1000, 25000)
        amount = rng.choice([small, large])

        # Date as text, e.g., "March 5, 2021" or "5 March 2021"
        date_style = rng.choice(["MDY", "DMY"])
        if date_style == "MDY":
            date_txt = f"{MONTHS[m - 1]} {d}, {y}"
        else:
            date_txt = f"{d} {MONTHS[m - 1]} {y}"

        if rng.random() < 0.6:
            amt_txt = f"{amount:,} dollars"
        else:
            amt_txt = f"${amount:,}"

        sentence = f"On {date_txt}, {payer_full} transferred {amt_txt} to {payee_full}."

        truth_date = f"{y:04d}-{m:02d}-{d:02d}"
        truth = {"payer": payer_full, "date": truth_date, "amount": amount}

        cot = (f'The person who pays is {payer_full}. The date is "{date_txt}", which is {truth_date}. '
               f'The amount is "{amt_txt}", which is {amount}.')

        question = ("Extract the payer, the date (as YYYY-MM-DD) and the amount (as a plain number) from this "
                    f'sentence and answer with a JSON object with the keys "payer", "date", "amount": {sentence}')

        if question in seen:
            continue
        seen.add(question)

        items.append({
            "id": f"extract_{seed}_{i}",
            "task": "extract",
            "kind": "json",
            "question": question,
            "truth": truth,
            "cot": cot,
        })

    return items