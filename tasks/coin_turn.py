import random


FIRST = ["Ka", "Sherrie", "Jamey", "Teressa", "Maybelle", "Shalonda", "Millicent", "Conception",
         "Sal", "Raymond", "Kristian", "Inga", "Elanor", "Ryan", "Shaunda", "Andree", "Audrie",
         "Dallas", "Phoebe", "Osvaldo", "Waldo", "Daniel", "Amy", "Elon", "Larry", "Sergey",
         "Bill", "Marta", "Jonas", "Lena", "Omar", "Priya", "Tomas", "Greta", "Nils", "Ayla"]

def gen_coin_turn(n: int, seed: int, people: int = 2) -> list[dict]:
    """
    Generates n tasks: a coin is heads up, some people flip it, is it still heads up?
    The answer is "yes" if an even number of people flipped the coin, otherwise "no".

    ARGS:
        n: number of tasks to generate
        seed: random seed for reproducibility
        people: number of people who may flip the coin default 2 
    """
    rng = random.Random(seed)
    items = []
    seen = set()
    tries = 0

    while len(items) < n:
        tries += 1
        if tries > 100 * n:
            raise ValueError(f"There are not enough unique questions for {n} tasks with {people} people.")
        i = len(items)

        names = rng.sample(FIRST, people)
        turns = []
        for name in names:
            turns.append(rng.random() < 0.5)

        # Build the question string
        question = "A coin is heads up."
        for name, turned in zip(names, turns):
            if turned:
                question += f" {name} flips the coin."
            else:
                question += f" {name} does not flip the coin."
        question += " Is the coin still heads up?"

        # Delete duplicate questions
        if question in seen:
            continue
        seen.add(question)

        turners = []
        for name, turned in zip(names, turns):
            if turned:
                turners.append(name)
        k = len(turners)

        if k % 2 == 0:
            truth = "yes"
        else:
            truth = "no"

        if k == 0:
            cot = ("The coin was flipped by no one. So the coin was flipped 0 times. The coin started "
                   "heads up, and it was not flipped, so it is still heads up.")
        else:
            who = " and ".join(turners)

            if k == 1:
                times = "1 time"
            else:
                times = f"{k} times"

            if k % 2 == 0:
                parity = "an even number"
                end = "it will still be heads up"
            else:
                parity = "an odd number"
                end = "it will be tails up"

            cot = (f"The coin was flipped by {who}. So the coin was flipped {times}, "
                   f"which is {parity}. The coin started heads up, so after {parity} of flips, {end}.")

        items.append({
            "id": f"cointurn{people}_{seed}_{i}",
            "task": f"cointurn{people}",
            "kind": "yesno",
            "question": question,
            "truth": truth,
            "cot": cot,
        })
    return items
