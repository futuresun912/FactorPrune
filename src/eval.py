"""Evaluation: WikiText-2 / C4-validation perplexity and optional 7-task zero-shot accuracy."""

import torch
import torch.nn as nn

from .data import get_loaders


@torch.no_grad()
def eval_ppl_wikitext(model, testenc, device):
    """Perplexity of a tokenized corpus in non-overlapping chunks of the model's sequence length."""
    testenc = testenc.input_ids
    nsamples = testenc.numel() // model.seqlen
    nlls = []
    for i in range(nsamples):
        if i % 20 == 0:
            print(f"  ppl sample {i}/{nsamples}")
        inputs = testenc[:, (i * model.seqlen):((i + 1) * model.seqlen)].to(device)
        inputs = inputs.reshape(1, model.seqlen)
        lm_logits = model(inputs).logits
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = inputs[:, 1:]
        loss = nn.CrossEntropyLoss()(
            shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))
        nlls.append(loss.float() * model.seqlen)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ppl.item()


def eval_ppl(model, tokenizer, device, dataset="wikitext2"):
    """Perplexity on 'wikitext2' (test split) or 'c4_val' (C4 validation)."""
    print(f"evaluating {dataset} perplexity")
    _, testloader = get_loaders(dataset, seed=0, seqlen=model.seqlen, tokenizer=tokenizer)
    return eval_ppl_wikitext(model, testloader, device)


def eval_zero_shot(model, tokenizer,
                   task_list=("boolq", "rte", "hellaswag", "winogrande",
                              "arc_challenge", "arc_easy", "openbookqa"),
                   num_fewshot=0, limit=None, batch_size=16):
    """Zero-shot accuracy on the already-pruned in-memory model via lm-eval-harness
    0.4.x. Returns {task: acc} plus the mean. The paper's runs used batch size 16
    and no limit for <=13B models (other batch sizes can shift accuracies slightly)."""
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    results = simple_evaluate(model=lm, tasks=list(task_list),
                              num_fewshot=num_fewshot, limit=limit, bootstrap_iters=0)
    res = results.get("results", results)
    accs = {}
    for t in task_list:
        if t in res:
            accs[t] = res[t].get("acc,none", res[t].get("acc"))
    accs["mean"] = sum(v for v in accs.values() if v is not None) / max(len(accs), 1)
    return accs
