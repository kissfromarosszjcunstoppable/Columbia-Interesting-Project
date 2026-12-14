import sys
from collections import defaultdict
import math
import random
import os
import os.path
"""
COMS W4705 - Natural Language Processing - Summer 2025 
Programming Homework 1 - Trigram Language Models
Daniel Bauer

Answerer of this work: Zhijie Chen
"""

def corpus_reader(corpusfile, lexicon=None): 
    with open(corpusfile,'r') as corpus: 
        for line in corpus: 
            if line.strip():
                sequence = line.lower().strip().split()
                if lexicon: 
                    yield [word if word in lexicon else "UNK" for word in sequence]
                else: 
                    yield sequence

def get_lexicon(corpus):
    word_counts = defaultdict(int)
    for sentence in corpus:
        for word in sentence: 
            word_counts[word] += 1
    return set(word for word in word_counts if word_counts[word] > 1) 



def get_ngrams(sequence, n):
    """
    COMPLETE THIS FUNCTION (PART 1)
    Given a sequence, this function should return a list of n-grams, where each n-gram is a Python tuple.
    This should work for arbitrary values of n >= 1.
    Given a sequence of tokens and an integer n, return a list of n-grams
    as tuples with (n-1) 'START's at the beginning and one 'STOP' at the end.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    # Padding
    padded_sequence = ['START'] * (n - 1) + sequence + ['STOP']
    # Extract n-grams
    ngrams = []
    for i in range(len(padded_sequence) - n + 1):
        ngram = tuple(padded_sequence[i:i + n])
        ngrams.append(ngram)
    return ngrams


class TrigramModel(object):
    
    def __init__(self, corpusfile):
    
        # Iterate through the corpus once to build a lexicon 
        generator = corpus_reader(corpusfile)
        self.lexicon = get_lexicon(generator)
        self.lexicon.add("UNK")
        self.lexicon.add("START")
        self.lexicon.add("STOP")
        self.total_unigrams = 0
    
        # Now iterate through the corpus again and count ngrams
        generator = corpus_reader(corpusfile, self.lexicon)
        self.count_ngrams(generator)


    def count_ngrams(self, corpus):
        """
        COMPLETE THIS METHOD (PART 2)
        Given a corpus iterator, populate dictionaries of unigram, bigram,
        and trigram counts. 
        """
        from collections import defaultdict

        self.unigramcounts = defaultdict(int)
        self.bigramcounts = defaultdict(int)
        self.trigramcounts = defaultdict(int)

        for sentence in corpus:
            # Unigram: n=1
            for unigram in get_ngrams(sentence, 1):
                self.unigramcounts[unigram] += 1
            # Bigram: n=2
            for bigram in get_ngrams(sentence, 2):
                self.bigramcounts[bigram] += 1
            # Trigram: n=3
            for trigram in get_ngrams(sentence, 3):
                self.trigramcounts[trigram] += 1
                
        self.total_unigrams = sum(self.unigramcounts.values())

        return

    def raw_trigram_probability(self,trigram):
        """
        COMPLETE THIS METHOD (PART 3)
        Returns the raw (unsmoothed) trigram probability
        """
        prefix = (trigram[0], trigram[1])
        prefix_count = self.bigramcounts.get(prefix, 0)
        if prefix_count == 0:
            return 1 / len(self.lexicon)  # Uniform distribution
        return self.trigramcounts.get(trigram, 0) / prefix_count

    def raw_bigram_probability(self, bigram):
        """
        COMPLETE THIS METHOD (PART 3)
        Returns the raw (unsmoothed) bigram probability
        """
        prefix = (bigram[0],)
        prefix_count = self.unigramcounts.get(prefix, 0)
        if prefix_count == 0:
            return 1 / len(self.lexicon)  # Uniform distribution
        return self.bigramcounts.get(bigram, 0) / prefix_count
    
    def raw_unigram_probability(self, unigram):
        """
        COMPLETE THIS METHOD (PART 3)
        Returns the raw (unsmoothed) unigram probability.
        """
        #hint: recomputing the denominator every time the method is called
        # can be slow! You might want to compute the total number of words once, 
        # store in the TrigramModel instance, and then re-use it.  
        return self.unigramcounts.get(unigram, 0) / self.total_unigrams

    def generate_sentence(self,t=20): 
        """
        COMPLETE THIS METHOD (OPTIONAL)
        Generate a random sentence from the trigram model. t specifies the
        max length, but the sentence may be shorter if STOP is reached.
        """
        result = []
        w1, w2 = 'START', 'START'
        for _ in range(t):
            candidates = []
            probs = []
            for trigram in self.trigramcounts:
                if trigram[0] == w1 and trigram[1] == w2:
                    candidates.append(trigram[2])
                    probs.append(self.raw_trigram_probability(trigram))
    
            if not candidates:  # if there is no candidate, use UNK
                candidates = list(self.lexicon)
                probs = [1 / len(self.lexicon)] * len(candidates)
    
            next_word = random.choices(candidates, weights=probs, k=1)[0]
            if next_word == 'STOP':
                result.append('STOP')
                break
            result.append(next_word)
            w1, w2 = w2, next_word
    
        return result    

    def smoothed_trigram_probability(self, trigram):
        """
        COMPLETE THIS METHOD (PART 4)
        Returns the smoothed trigram probability (using linear interpolation). 
        """
        lambda1 = 1/3.0
        lambda2 = 1/3.0
        lambda3 = 1/3.0
        
        trigram_prob = self.raw_trigram_probability(trigram)
        bigram_prob = self.raw_bigram_probability(trigram[1:])  # (w1, w2) -> P(w2 | w1)
        unigram_prob = self.raw_unigram_probability((trigram[2],))  # (w,) -> P(w)
    
        return lambda1 * trigram_prob + lambda2 * bigram_prob + lambda3 * unigram_prob
        
    def sentence_logprob(self, sentence):
        """
        COMPLETE THIS METHOD (PART 5)
        Returns the log probability of an entire sequence.
        """
        logprob = 0.0
        trigrams = get_ngrams(sentence, 3)
    
        for trigram in trigrams:
            prob = self.smoothed_trigram_probability(trigram)
            if prob > 0.0:
                logprob += math.log2(prob)
            else:
                # Avoid math domain error; use very low probability
                logprob += float("-inf")
    
        return logprob

    def perplexity(self, corpus):
        """
        COMPLETE THIS METHOD (PART 6) 
        Returns the log probability of an entire sequence.
        """
        total_logprob = 0.0
        total_words = 0
    
        for sentence in corpus:
            total_logprob += self.sentence_logprob(sentence)
            total_words += len(sentence) + 1  # include STOP token
    
        l = total_logprob / total_words
        return pow(2, -l)


def essay_scoring_experiment(training_file1, training_file2, testdir1, testdir2):

        model1 = TrigramModel(training_file1)
        model2 = TrigramModel(training_file2)

        total = 0
        correct = 0       
 
        for f in os.listdir(testdir1):
            if not f.endswith(".txt"):
                continue
            total += 1
            pp1 = model1.perplexity(corpus_reader(os.path.join(testdir1, f), model1.lexicon))
            pp2 = model2.perplexity(corpus_reader(os.path.join(testdir1, f), model2.lexicon))
            if pp1 < pp2:  # predicted as high (correct)
                correct += 1
    
        for f in os.listdir(testdir2):
            if not f.endswith(".txt"):
                continue
            total += 1
            pp1 = model1.perplexity(corpus_reader(os.path.join(testdir2, f), model1.lexicon))
            pp2 = model2.perplexity(corpus_reader(os.path.join(testdir2, f), model2.lexicon))
            if pp2 < pp1:  # predicted as low (correct)
                correct += 1
        
        return correct / total  # return accuracy as float

if __name__ == "__main__":

    # model = TrigramModel(sys.argv[1]) # sys.argv[1] = training corpus
    
    # print("Evaluating perplexity on training corpus...")
    # train_corpus = corpus_reader(sys.argv[1], model.lexicon)
    # print("Train Perplexity:", model.perplexity(train_corpus))

    # print("Evaluating perplexity on test corpus...")
    # test_corpus = corpus_reader(sys.argv[2], model.lexicon)  # sys.argv[2] = test corpus
    # print("Test Perplexity:", model.perplexity(test_corpus))
    
    model = TrigramModel('brown_train.txt')
    
    print("Evaluating perplexity on training corpus brown")
    train_corpus = corpus_reader('brown_train.txt', model.lexicon)
    print("Train Perplexity:", model.perplexity(train_corpus))

    print("Evaluating perplexity on test corpus brown")
    test_corpus = corpus_reader('brown_test.txt', model.lexicon)
    print("Test Perplexity:", model.perplexity(test_corpus))


    acc = essay_scoring_experiment(
        'ets_toefl_data/train_high.txt',
        'ets_toefl_data/train_low.txt',
        'ets_toefl_data/test_high',
        'ets_toefl_data/test_low'
    )
    print("Essay scoring accuracy:", acc)

    # put test code here...
    # or run the script from the command line with 
    # $ python -i trigram_model.py [corpus_file]
    # >>> 
    #
    # you can then call methods on the model instance in the interactive 
    # Python prompt.