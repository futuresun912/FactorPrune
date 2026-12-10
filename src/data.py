"""Calibration and evaluation data.

C4 (a single training shard) is used for calibration, following the standard
one-shot-pruning protocol; WikiText-2 test and C4 validation are used for
perplexity. Adapted from
https://github.com/IST-DASLab/sparsegpt/blob/master/datautils.py
"""

import random

import numpy as np
import torch
from datasets import load_dataset


def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)


class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids


def get_wikitext2(nsamples, seed, seqlen, tokenizer):
    traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    trainenc = tokenizer(" ".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc


def get_c4(nsamples, seed, seqlen, tokenizer):
    # NOTE: newer `datasets` versions reject the legacy 'allenai--c4' config
    # name; passing only data_files (no config) selects the right shard.
    traindata = load_dataset('allenai/c4',
                             data_files={'train': 'en/c4-train.00000-of-01024.json.gz'},
                             split='train')

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, None


def get_c4_val(seqlen, tokenizer):
    """C4 validation perplexity set: the first 1,100 documents of the first
    validation shard, joined and truncated to 256 sequences (SparseGPT/Wanda
    convention). This is the held-out metric the paper uses to select the rank.
    Disjoint from the calibration data, which comes from a training shard."""
    valdata = load_dataset('allenai/c4',
                           data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'},
                           split='validation')
    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
    return TokenizerWrapper(valenc.input_ids[:, :(256 * seqlen)])


def get_loaders(name, nsamples=128, seed=0, seqlen=2048, tokenizer=None):
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, tokenizer)
    if name == 'c4_val':
        return None, get_c4_val(seqlen, tokenizer)
    if 'c4' in name:
        return get_c4(nsamples, seed, seqlen, tokenizer)
    raise ValueError(f"unknown dataset {name}")
