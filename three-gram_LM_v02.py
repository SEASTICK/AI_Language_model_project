"""
3-gram Language Model implementation.

Sample code for MMS320-HT25 at Chalmers University of Technology.

To run this file you need to have the sherlock_holmes.txt file in the current directory.

Author: Marco Della Vedova <marco.della.vedova@chalmers.se> - Nov. 2025
"""

from collections import Counter
import random

# The following code was useful in the first implementation, but now it is not needed.

# Sample text from Shakespeare's Hamlet
# text = (
#     "To be, or not to be, that is the question:\n"
#     "Whether 'tis nobler in the mind to suffer\n"
#     "The slings and arrows of outrageous fortune,\n"
#     "Or to take arms against a sea of troubles\n"
# )

# Preprocess the text: remove newlines
# and extra spaces
# text = text.replace("\n", " ").replace("  ", " ")
# print(text)

class ThreeGram:
    """A simple 3-gram language model."""

    def __init__(self, N):
        # Dictionary to hold n-gram counts: it has 3-grams as keys and Counters of next characters as values
        self.N = N
        self.counts = {}

    def train(self, text):
        """
        Train the model on the given text by building n-gram counts.

        This method populates the self.counts dictionary by iterating through the text
        and recording how many times each character follows each n-gram.

        Args:
            text (str): The training text from which to build the n-gram model.
                       Should be at least n+1 characters long.

        Returns:
            None: The method modifies self.counts in-place.

        Example:
            If text="hello":
            - The 3-gram "hel" is followed by "l"
            - The 3-gram "ell" is followed by "o"
        """
        for i in range(len(text)-self.N):
            ngram = text[i:i+self.N]
            next_char = text[i+self.N]
            if ngram not in self.counts:
                self.counts[ngram] = Counter()
            self.counts[ngram][next_char] += 1
    
    def next_token_probability(self, ngram):
        """Predict the next character given an n-gram. Note that this method is not used in the experiments."""
        if ngram not in self.counts:
            return None
        next_chars = self.counts[ngram]
        total = next_chars.total()
        next_char_prob = {char: count/total for char, count in next_chars.items()}
        return next_char_prob
    
    def generate_next_char(self, context, randomize=True):
        """Generate the next character for a given context."""
        context_window = context[-self.N:]
        if context_window not in self.counts:
            return None
        counter = self.counts[context_window]
        if randomize:
            chars, weights = list(counter.keys()), list(counter.values())
            sample = random.sample(chars, 1, counts=weights)
            return sample[0]
        else:  # Deterministic behavior: always take the character with the highest probability
            out = counter.most_common(1)[0][0]
            return out
    
    def generate_text(self, prompt, length=20):
        """Generate text of a given length starting from a initial n-gram (the prompt)."""
        current_ngram = prompt[-self.N:]
        output = prompt
        for i in range(length + len(prompt)):
            # print(output)  # For debugging
            next_char_probs = self.next_token_probability(current_ngram)
            if next_char_probs is None:
                break
            next_char = max(next_char_probs, key=next_char_probs.get)
            output += next_char
            current_ngram = output[-self.N:]
        return output


def read_text_file(filepath):
    """Read a text file from the Project Gutenberg and return a single string containing its content."""
    text = ""
    with open(filepath, "r", encoding="utf-8") as f:
        skip_line = True
        for line in f.readlines():
            if "START OF THE PROJECT GUTENBERG" in line:
                skip_line = False
                continue
            if "END OF THE PROJECT GUTENBERG" in line:
                skip_line = True
            if not skip_line and len(line) > 1: 
                text += line.strip() + " "
    return text


sherlock = read_text_file("sherlock_holmes.txt")
shakespeare = read_text_file("shakespeare.txt")
skalpen = read_text_file('den_ljusa_skalpen.txt')

lm = ThreeGram(N=3)

böcker = [sherlock, shakespeare, skalpen]

for n in böcker:
    lm.counts.clear()     #Funtkion hämtad från chatGtp för att nollställa så att inte tidigare texter byggs på varandra
    lm.train(n)
    print(lm.generate_text("Once uppon a time", length=50))






#print(lm.counts)
#print(lm.counts[" th"])
#print(lm.next_token_probability(" th"))
#print(lm.generate_next_char(" th"))



