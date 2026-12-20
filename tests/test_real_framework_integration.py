import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("accelerate")

from veripattern.trainguard.adapters import VeriPatternHFTrainCallback


class _TinyTextDataset(torch.utils.data.Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids = [(hash_word(w) % 50) + 1 for w in self.texts[idx].split()][:8]
        ids += [0] * (8 - len(ids))
        return {"text": self.texts[idx], "input_ids": ids, "labels": idx % 2}


def hash_word(word: str) -> int:
    return sum(ord(c) for c in word)


def _collate(batch):
    return {"input_ids": torch.tensor([b["input_ids"] for b in batch]),
            "labels": torch.tensor([b["labels"] for b in batch])}


def _trainer(tmp_path, train_texts, eval_texts, callback):
    config = transformers.BertConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                     intermediate_size=32, num_labels=2, max_position_embeddings=16)
    torch.manual_seed(0)
    model = transformers.BertForSequenceClassification(config)
    args = transformers.TrainingArguments(output_dir=str(tmp_path), num_train_epochs=1, per_device_train_batch_size=4,
                                          logging_steps=1, report_to=[], save_strategy="no", use_cpu=True,
                                          remove_unused_columns=False)
    return transformers.Trainer(model=model, args=args, train_dataset=_TinyTextDataset(train_texts),
                                eval_dataset=_TinyTextDataset(eval_texts), data_collator=_collate,
                                callbacks=[callback])


TRAIN = [f"training sentence number {i} about topic alpha beta gamma delta" for i in range(8)]


def test_real_hf_trainer_records_history_and_blocks_overlapping_eval(tmp_path):
    ok = VeriPatternHFTrainCallback()
    clean = [f"held out evaluation line {i} on unrelated cooking pasta topic" for i in range(4)]
    trainer = _trainer(tmp_path / "ok", TRAIN, clean, ok)
    assert ok.audit_trainer(trainer).has_failures is False
    trainer.train()
    assert ok.monitor.to_history().steps_recorded >= 1

    leaky = VeriPatternHFTrainCallback()
    with pytest.raises(RuntimeError, match="blocked training"):
        leaky.audit_trainer(_trainer(tmp_path / "leak", TRAIN, TRAIN[:4], leaky))


def test_real_pytorch_training_loop_through_adapter():
    import numpy as np
    import pandas as pd

    from veripattern.trainguard import train

    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 4))
    frame = pd.DataFrame(x, columns=list("abcd"))
    frame["target"] = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(int)
    net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
    report = train(net, frame.iloc[:150], target="target", test_data=frame.iloc[150:])
    assert report.training_config.framework == "pytorch"
    assert report.training_history.steps_recorded >= 1
