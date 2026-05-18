import os
import torch
from datasets import load_dataset
from transformers import (
    BertTokenizer, 
    BertForMaskedLM, 
    DataCollatorForLanguageModeling, 
    TrainingArguments, 
    Trainer
)

def main():
    print("Loading pre-trained BERT model and tokenizer...")
    model_name = "bert-base-uncased"
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForMaskedLM.from_pretrained(model_name)

    print("Downloading WikiText-2 dataset...")
    # WikiText-2 is a small, high-quality human text dataset
    try:
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        print("Please ensure you have internet access to download from Hugging Face.")
        return

    def tokenize_function(examples):
        return tokenizer(examples["text"], return_special_tokens_mask=True)

    print("Tokenizing the dataset...")
    tokenized_datasets = dataset.map(
        tokenize_function, 
        batched=True, 
        num_proc=4, 
        remove_columns=["text"]
    )

    # Group texts into chunks of block_size
    block_size = 128
    def group_texts(examples):
        concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        total_length = (total_length // block_size) * block_size
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        return result

    print("Grouping text sequences...")
    lm_datasets = tokenized_datasets.map(
        group_texts, 
        batched=True, 
        batch_size=1000, 
        num_proc=4
    )

    # Data Collator for Masked Language Modeling (masks 15% of words)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, 
        mlm_probability=0.15
    )

    output_dir = "./models/humanify-bert"
    os.makedirs(output_dir, exist_ok=True)
    
    # Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        learning_rate=2e-5,
        num_train_epochs=3, # 3 Epochs is good for a thesis proof of concept
        weight_decay=0.01,
        per_device_train_batch_size=8, # Small batch size to avoid out-of-memory on laptops
        per_device_eval_batch_size=8,
        save_total_limit=2,
    )

    print("Initializing Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=lm_datasets["train"],
        eval_dataset=lm_datasets["validation"],
        data_collator=data_collator,
    )

    print("Starting Model Fine-Tuning... (This will take time depending on your hardware)")
    trainer.train()

    print(f"Training complete! Saving custom model to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Done!")

if __name__ == "__main__":
    main()
