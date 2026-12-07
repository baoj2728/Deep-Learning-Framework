import os

import numpy as np
from needle import backend_ndarray as nd
from needle import Tensor

class Dictionary(object):
    def __init__(self):
        self.word2idx = {}
        self.idx2word = []

    def add_word(self, word):
        ### BEGIN YOUR SOLUTION
        if word not in self.word2idx:
            self.word2idx[word] = len(self.idx2word)
            self.idx2word.append(word)
        return self.word2idx[word]
        ### END YOUR SOLUTION

    def __len__(self):
        ### BEGIN YOUR SOLUTION
        return len(self.idx2word)
        ### END YOUR SOLUTION


class Corpus(object):
    def __init__(self, base_dir, max_lines=None):
        self.dictionary = Dictionary()
        self.train = self.tokenize(os.path.join(base_dir, 'train.txt'), max_lines)
        self.test = self.tokenize(os.path.join(base_dir, 'test.txt'), max_lines)

    def tokenize(self, path, max_lines=None):
        ### BEGIN YOUR SOLUTION
        ids = []
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_lines is not None and i >= max_lines:
                    break
                words = line.strip().split() + ["<eos>"]
                for word in words:
                    ids.append(self.dictionary.add_word(word))
        return ids
        ### END YOUR SOLUTION


def batchify(data, batch_size, device, dtype):
    ### BEGIN YOUR SOLUTION
    nbatch = len(data) // batch_size
    data = np.array(data[:nbatch * batch_size], dtype=dtype)
    return data.reshape(batch_size, nbatch).T.copy()
    ### END YOUR SOLUTION


def get_batch(batches, i, bptt, device=None, dtype=None):
    ### BEGIN YOUR SOLUTION
    seq_len = min(bptt, len(batches) - 1 - i)
    data = batches[i:i + seq_len]
    target = batches[i + 1:i + 1 + seq_len].reshape(-1)

    data = Tensor(data, device=device, dtype=dtype, requires_grad=False)
    target = Tensor(target, device=device, dtype=dtype, requires_grad=False)
    return data, target
    ### END YOUR SOLUTION