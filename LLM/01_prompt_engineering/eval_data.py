"""Hand-written labelled eval sets. No downloads.

Two tasks chosen to stress *different* prompting techniques:

- SENTIMENT: short, tricky sentences (sarcasm, negation, mixed feelings). These
  reward in-context examples (few-shot) far more than step-by-step reasoning.
- MATH: multi-step word problems (GSM8K-style). These reward chain-of-thought
  because the model must hold intermediate results before the final number.

Labels are the ground truth we score against.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Task A: sentiment. Label is one of: positive / negative / neutral.
# Deliberately tricky: sarcasm, double negation, mixed clauses.
# ---------------------------------------------------------------------------
SENTIMENT: list[dict[str, str]] = [
    {"text": "Oh great, another meeting that could have been an email.", "label": "negative"},
    {"text": "The food was not bad at all, honestly quite lovely.", "label": "positive"},
    {"text": "I don't hate it, but I wouldn't buy it again.", "label": "negative"},
    {"text": "Wow, five stars for waiting two hours to be ignored.", "label": "negative"},
    {"text": "It works. That's about all I can say for it.", "label": "neutral"},
    {"text": "Never have I been so pleasantly surprised by a budget phone.", "label": "positive"},
    {"text": "The plot was fine, the acting less so, the ending ruined it.", "label": "negative"},
    {"text": "Sure, because losing my luggage is exactly what I wanted.", "label": "negative"},
    {"text": "Not the worst coffee I've had this week.", "label": "neutral"},
    {"text": "I can't say I'm unhappy with how this turned out.", "label": "positive"},
    {"text": "The screen is gorgeous, but the battery is a disaster.", "label": "negative"},
    {"text": "Fantastic. My package arrived crushed. Just fantastic.", "label": "negative"},
    {"text": "It's neither good nor bad, just kind of there.", "label": "neutral"},
    {"text": "Against all odds, this cheap umbrella survived the storm.", "label": "positive"},
    {"text": "I was skeptical, and sadly I was right to be.", "label": "negative"},
    {"text": "Hard to complain about free dessert, I suppose.", "label": "positive"},
    {"text": "The staff were rude, but the view almost made up for it.", "label": "negative"},
    {"text": "This update didn't break anything, which is a first.", "label": "positive"},
    {"text": "Meh. It exists. People use it. Fine.", "label": "neutral"},
    {"text": "Yeah, the 'unlimited' plan has a limit. Shocking.", "label": "negative"},
    {"text": "I expected disaster and got a mild inconvenience instead.", "label": "positive"},
    {"text": "The hotel was clean; the neighbourhood, not so much.", "label": "negative"},
    {"text": "Couldn't be happier with this ridiculous little gadget.", "label": "positive"},
    {"text": "It's not that it's slow, it's that it barely runs.", "label": "negative"},
    {"text": "Delivered on time, packaged well, product is average.", "label": "neutral"},
    {"text": "Bravo on removing the one feature everyone actually used.", "label": "negative"},
    {"text": "I have no strong feelings about this stapler.", "label": "neutral"},
    {"text": "Surprisingly, the sequel is better than the original.", "label": "positive"},
    {"text": "Great value if you enjoy things that stop working.", "label": "negative"},
    {"text": "Nothing special, but it does the job it promised.", "label": "neutral"},
]

# ---------------------------------------------------------------------------
# Task B: math word problems. Answer is an integer (as a string for exact match).
# Each requires 2-4 arithmetic steps.
# ---------------------------------------------------------------------------
MATH: list[dict[str, str]] = [
    {"text": "A baker made 84 muffins and sold them in boxes of 6. Each box sells for 9 dollars. How much money did the baker make?", "answer": "126"},
    {"text": "Tom has 3 times as many marbles as Sara. Sara has 14 marbles. If Tom gives 10 marbles away, how many does Tom have left?", "answer": "32"},
    {"text": "A tank holds 240 litres. It is 3/4 full. If 30 litres are used, how many litres remain?", "answer": "150"},
    {"text": "A shirt costs 40 dollars. It is discounted 25%, then 5 dollars is taken off at checkout. What is the final price?", "answer": "25"},
    {"text": "A train travels 60 km in the first hour and 80 km in the second hour. What is its average speed over the two hours?", "answer": "70"},
    {"text": "There are 5 rows of chairs with 8 chairs each. 12 chairs are removed. How many chairs remain?", "answer": "28"},
    {"text": "Ann reads 25 pages a day for 6 days, then 40 pages on day 7. How many pages total?", "answer": "190"},
    {"text": "A phone costs 800 dollars. Tax is 10%. You pay in 4 equal monthly instalments. How much is each instalment?", "answer": "220"},
    {"text": "A farmer has 96 apples. He keeps 1/3 and splits the rest equally among 8 friends. How many apples does each friend get?", "answer": "8"},
    {"text": "A car uses 6 litres of fuel per 100 km. How many litres are needed for a 350 km trip?", "answer": "21"},
    {"text": "A class has 30 students. 40% are boys. How many girls are in the class?", "answer": "18"},
    {"text": "You buy 3 notebooks at 4 dollars each and 2 pens at 3 dollars each. You pay with a 50 dollar note. How much change?", "answer": "32"},
    {"text": "A rope 45 metres long is cut into pieces of 3 metres. Each cut takes 2 seconds. How many seconds to make all cuts?", "answer": "28"},
    {"text": "A worker earns 18 dollars an hour and works 7 hours, plus a 25 dollar bonus. What is the total pay?", "answer": "151"},
    {"text": "A rectangle is 12 cm long and 5 cm wide. What is its perimeter?", "answer": "34"},
    {"text": "Sam saved 15 dollars a week for 8 weeks, then spent 45 dollars. How much does he have left?", "answer": "75"},
    {"text": "A recipe needs 2 eggs per cake. You have 30 eggs. How many cakes can you make, and how many eggs are left over? Give the number of cakes.", "answer": "15"},
    {"text": "A bus can carry 52 passengers. On a school trip there are 3 full buses plus one bus with 19 passengers. How many passengers went on the trip?", "answer": "175"},
    {"text": "A store had 200 items. It sold 35% on Monday and 40 items on Tuesday. How many items remain?", "answer": "90"},
    {"text": "Three friends split a 90 dollar bill equally, then each leaves a 4 dollar tip. How much does each friend pay in total?", "answer": "34"},
]
