import os
from typing import Dict, Any, Optional
from transformers import AutoTokenizer, DataCollatorForLanguageModeling
from datasets import load_dataset


def build_tokenizer(model_name: str):
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def format_example(example: Dict[str, Any], tokenizer: AutoTokenizer):
    """
    Tries to format a single Tulu-style example into a single causal LM sequence.
    Works with chat-style 'messages' or 'prompt'/'response'.
    """
    if "messages" in example and isinstance(example["messages"], list):
        # Try to use chat template if available, otherwise format manually
        if hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None:
            text = tokenizer.apply_chat_template(
                example["messages"], tokenize=False, add_generation_prompt=False
            )
        else:
            # Manual formatting for chat messages
            parts = []
            for msg in example["messages"]:
                role = msg.get("role", "").upper()
                content = msg.get("content", "")
                if role == "USER":
                    parts.append(f"USER: {content}")
                elif role == "ASSISTANT":
                    parts.append(f"ASSISTANT: {content}")
                elif role == "SYSTEM":
                    parts.append(f"SYSTEM: {content}")
                else:
                    parts.append(content)
            text = "\n".join(parts)
    elif "prompt" in example and "response" in example:
        text = f"USER: {example['prompt'].strip()}\nASSISTANT: {example['response'].strip()}"
    else:
        # Fallback: try to find any text field
        text = ""
        if isinstance(example, dict):
            for k, v in example.items():
                if isinstance(v, str) and len(v) > 0:
                    text = v
                    break
    return text


def tokenize_fn(examples, tokenizer: AutoTokenizer, max_len: int):
    """
    Process a batch of examples. When batched=True, examples is a dict with keys mapping to lists.
    """
    # Handle dict-like objects (including LazyBatch)
    if hasattr(examples, "keys") and hasattr(examples, "__getitem__"):
        keys = list(examples.keys())
        if len(keys) > 0:
            batch_size = len(examples[keys[0]])
            example_list = [
                {k: examples[k][i] for k in keys} for i in range(batch_size)
            ]
        else:
            example_list = []
    else:
        # Fallback: treat as list of examples
        example_list = examples if isinstance(examples, list) else [examples]

    texts = [format_example(ex, tokenizer) for ex in example_list]
    out = tokenizer(texts, truncation=True, max_length=max_len)
    return out


def prepare_data(
    tokenizer,
    dataset_name: str,
    train_split: str,
    eval_split: str,
    max_len: int,
    max_train_samples: Optional[int],
    max_eval_samples: Optional[int],
):
    ds = load_dataset(dataset_name)

    # Handle datasets that only have a train split (like Tulu-3)
    if eval_split not in ds:
        full_train = ds[train_split]
        # Use 5% of data for validation, or at least max_eval_samples if specified
        eval_size = (
            max_eval_samples
            if max_eval_samples
            else max(512, int(len(full_train) * 0.05))
        )
        eval_size = min(eval_size, len(full_train))

        eval_ = full_train.select(range(eval_size))
        train = full_train.select(range(eval_size, len(full_train)))
    else:
        train = ds[train_split]
        eval_ = ds[eval_split]

    if max_train_samples:
        train = train.select(range(min(max_train_samples, len(train))))
    if max_eval_samples and eval_split in ds:
        eval_ = eval_.select(range(min(max_eval_samples, len(eval_))))

    def _map(batch):
        return tokenize_fn(
            batch["__dict__"] if "__dict__" in batch else batch, tokenizer, max_len
        )

    # Datasets map: provide batched=True to speed up
    train_tok = train.map(
        lambda ex: tokenize_fn(ex, tokenizer, max_len),
        batched=True,
        remove_columns=train.column_names,
    )
    eval_tok = eval_.map(
        lambda ex: tokenize_fn(ex, tokenizer, max_len),
        batched=True,
        remove_columns=eval_.column_names,
    )

    # Causal LM wants labels==input_ids
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    return train_tok, eval_tok, data_collator
