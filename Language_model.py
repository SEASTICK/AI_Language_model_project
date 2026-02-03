# Skriven av Gustav Andersson (20041202-4291) and Philip Sjöqvist (20040420-1477)
# 2025-11-19
# Denna koden använder en language model för att generera text baserat på tre olika böcker. Modellen 
# genererar två typer av text, den mest sannolika texten och en slumpmässig text baserat på sannolikhet. 




"""
3-gram Language Model implementation.

Sample code for MMS320-HT25 at Chalmers University of Technology.

To run this file you need to have the sherlock_holmes.txt file in the current directory.

Author: Marco Della Vedova <marco.della.vedova@chalmers.se> - Nov. 2025
"""

from collections import Counter
import random
import time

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
        current_ngram1 = prompt[-self.N:]

        prob_output = prompt
        random_output = prompt

        for i in range(length + len(prompt)):
            # print(output)  # For debugging
            next_char_probs = self.next_token_probability(current_ngram) # Ändrar till sannolikheten
            next_random_char = self.generate_next_char(current_ngram1, randomize=True)   # Random sannolikhet
            if next_random_char is None: # Om ingen bokstav i slutet 
                break
            if next_char_probs is None:  # Om ingen bokstav i slutet 
                break
            next_char = max(next_char_probs, key=next_char_probs.get)   # Bokstav med störst sannolikhet
            

            random_output += next_random_char # Lägger till random bokstav
            prob_output += next_char # Lägger till mest sannolika bokstav

            current_ngram = prob_output[-self.N:] # Uppdaterar ngram för mest sannolika
            current_ngram1 = random_output[-self.N:] # Uppdaterar ngram för random
        return prob_output, random_output # Skapar båda outputs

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




sherlock = read_text_file("sherlock_holmes.txt")      # Läser in text filer
shakespeare = read_text_file("shakespeare.txt")
skalpen = read_text_file('den_ljusa_skalpen.txt')

N_numbers= [1, 3, 5]     # Olika N värden att testa          
böcker = [sherlock, shakespeare, skalpen]  # Lista med böcker
for i in range (3):  # Loopar över N värdena
    start = time.time() 
    print('-'*100)
    print('N=', N_numbers[i])  #Skriver ut N värdet
    lm = ThreeGram(N=N_numbers[i])  # Skapar en modell med N värdet

    print('Most probable:')  #Skriver ut mest sannolika texterna
    for n in böcker: 
        lm.counts.clear()     #Funtkion hämtad från chatGtp för att nollställa så att inte tidigare texter byggs på varandra
        lm.train(n)  #Tränar modellen på boken
        prob_output, random_output = lm.generate_text("Once upon a time", length=50)  #Genererar text
        print(prob_output)
        #print(f' Tid: {(time.time() - start):.2f}')  #Skriver ut tid för varje bok
    

    print(' ')
    start2 = time.time()

    print('Random:')  #Skriver ut random texterna
    for n in böcker:
        lm.counts.clear()     #Funtkion hämtad från chatGtp för att nollställa så att inte tidigare texter byggs på varandra
        lm.train(n)
        prob_output, random_output = lm.generate_text("Once upon a time", length=50)
        print(random_output)
        #print(f' Tid: {(time.time() - start2):.2f}')  #Skriver ut tid för varje bok




#print(lm.counts)
#print(lm.counts[" th"])
#print(lm.next_token_probability(" th"))
#print(lm.generate_next_char(" th"))



