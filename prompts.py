from evaluation.evaluation import truth_as_text
from tasks.coin_turn import gen_coin_turn
from tasks.last_letter import gen_letters, gen_extract


#Generate few-shot examples for the tasks.
FEW_SHOT_EXAMPLE_SEED = 999

GSM8K_EXAMPLES = [
    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
     "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6.", "6"),
    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
     "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.", "5"),
    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
     "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39.", "39"),
    ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
     "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8.", "8"),
    ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
     "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9.", "9"),
    ("There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
     "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29.", "29"),
    ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
     "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls.", "33"),
    ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
     "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8.", "8"),
]



def few_shot_examples(task):
    """Returns a list of (question, chain-of-thought, answer) for the given task."""
    if task == "gsm8k":
        return GSM8K_EXAMPLES

    if task.startswith("cointurn"):
        pool = gen_coin_turn(40, FEW_SHOT_EXAMPLE_SEED, people=2)
        yes = [x for x in pool if x["truth"] == "yes"][:4]
        no = [x for x in pool if x["truth"] == "no"][:4]
        items = []
        for a, b in zip(yes, no):
            items += [a, b]
    elif task.startswith("letters"):
        items = gen_letters(4, FEW_SHOT_EXAMPLE_SEED, words=2)
    elif task == "extract":
        items = gen_extract(4, FEW_SHOT_EXAMPLE_SEED)
    else:
        raise ValueError(task)

    return [(x["question"], x["cot"], truth_as_text(x)) for x in items]


def example_questions(task):
    return {q for q, _, _ in few_shot_examples(task)}


def build_prompt(item, mode):
    # mode ist "direct" oder "cot"
    parts = []
    for q, cot, ans in few_shot_examples(item["task"]):
        if mode == "cot":
            parts.append(f"Q: {q}\nA: {cot} So the answer is {ans}.")
        else:
            parts.append(f"Q: {q}\nA: The answer is {ans}.")
    parts.append(f"Q: {item['question']}\nA:")
    return "\n\n".join(parts)
