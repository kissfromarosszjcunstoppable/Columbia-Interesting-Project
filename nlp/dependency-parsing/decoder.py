import sys
import copy

import numpy as np
import torch

from conll_reader import DependencyStructure, DependencyEdge, conll_reader
from extract_training_data import FeatureExtractor, State
from train_model import DependencyModel

class Parser(object):

    def __init__(self, extractor, modelfile):
        self.extractor = extractor

        # Create a new model and load the parameters
        self.model = DependencyModel(len(extractor.word_vocab), len(extractor.output_labels))
        self.model.load_state_dict(torch.load(modelfile))
        sys.stderr.write("Done loading model")

        # The following dictionary from indices to output actions will be useful
        self.output_labels = dict([(index, action) for (action, index) in extractor.output_labels.items()])
    
    def parse_sentence(self, words, pos):
        state = State(range(1, len(words)))  # buffer = [len-1, ..., 1]
        state.stack.append(0)                # start with ROOT
    
        while state.buffer:
            # 1. Get input features
            features = self.extractor.get_input_representation(words, pos, state)
            input_tensor = torch.LongTensor(features).unsqueeze(0)  # shape: (1, 6)
    
            # 2. Predict scores
            with torch.no_grad():
                scores = self.model(input_tensor)  # shape: (1, 91)
            probs = torch.softmax(scores[0], dim=0).numpy()  # shape: (91,)
    
            # 3. Rank actions by score (highest first)
            ranked_actions = sorted(enumerate(probs), key=lambda x: -x[1])
    
            # 4. Find first valid action
            for index, _ in ranked_actions:
                action, label = self.output_labels[index]
    
                # Shift: legal if buffer is non-empty
                if action == "shift":
                    if len(state.buffer) > 0:
                        state.shift()
                        break
    
                # Left-arc: legal if stack has at least 1 item and top is not ROOT
                elif action == "left_arc":
                    if len(state.stack) > 0 and state.stack[-1] != 0:
                        state.left_arc(label)
                        break
    
                # Right-arc: legal if stack has at least 1 item
                elif action == "right_arc":
                    if len(state.stack) > 0:
                        state.right_arc(label)
                        break
    
        # Build dependency structure from resulting state.deps
        result = DependencyStructure()
        for parent, child, rel in state.deps:
            result.add_deprel(DependencyEdge(child, words[child], pos[child], parent, rel))
    
        return result




if __name__ == "__main__":

    WORD_VOCAB_FILE = 'data/words.vocab'

    try:
        word_vocab_f = open(WORD_VOCAB_FILE,'r')
    except FileNotFoundError:
        print("Could not find vocabulary files {} and {}".format(WORD_VOCAB_FILE))
        sys.exit(1)

    extractor = FeatureExtractor(word_vocab_f)
    parser = Parser(extractor, sys.argv[1])

    with open(sys.argv[2],'r') as in_file:
        for dtree in conll_reader(in_file):
            words = dtree.words()
            pos = dtree.pos()
            deps = parser.parse_sentence(words, pos)
            print(deps.print_conll())
            print()

# if __name__ == "__main__":

#     WORD_VOCAB_FILE = 'data/words.vocab'
#     POS_VOCAB_FILE = 'data/pos.vocab'

#     try:
#         word_vocab_f = open(WORD_VOCAB_FILE,'r')
#         pos_vocab_f = open(POS_VOCAB_FILE,'r')
#     except FileNotFoundError:
#         print("Could not find vocabulary files {} and {}".format(WORD_VOCAB_FILE, POS_VOCAB_FILE))
#         sys.exit(1)

#     extractor = FeatureExtractor(word_vocab_f, pos_vocab_f)
#     parser = Parser(extractor, sys.argv[1])

#     with open(sys.argv[2],'r') as in_file:
#         for dtree in conll_reader(in_file):
#             words = dtree.words()
#             pos = dtree.pos()
#             deps = parser.parse_sentence(words, pos)
#             print(deps.print_conll())
#             print()