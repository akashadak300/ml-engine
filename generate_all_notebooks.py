import json

def get_notebook_json(title, dataset_code, output_model_name):
    return {
      "cells": [
        {
          "cell_type": "markdown",
          "metadata": {},
          "source": [
            f"# Humanify: {title}\n",
            "This notebook is designed to run on Google Colab T4 GPUs."
          ]
        },
        {
          "cell_type": "code",
          "execution_count": None,
          "metadata": {},
          "outputs": [],
          "source": [
            "!pip install transformers datasets accelerate torch\n"
          ]
        },
        {
          "cell_type": "code",
          "execution_count": None,
          "metadata": {},
          "outputs": [],
          "source": [
            "from google.colab import drive\n",
            "print('Mounting Google Drive to save checkpoints securely...')\n",
            "drive.mount('/content/drive')\n"
          ]
        },
        {
          "cell_type": "code",
          "execution_count": None,
          "metadata": {},
          "outputs": [],
          "source": [
            "import os\n",
            "import torch\n",
            "from datasets import load_dataset\n",
            "from transformers import (\n",
            "    RobertaTokenizerFast, \n",
            "    RobertaForMaskedLM, \n",
            "    DataCollatorForLanguageModeling, \n",
            "    TrainingArguments, \n",
            "    Trainer\n",
            ")\n",
            "\n",
            "print('Loading RoBERTa model and tokenizer...')\n",
            "model_name = 'roberta-base'\n",
            "tokenizer = RobertaTokenizerFast.from_pretrained(model_name)\n",
            "model = RobertaForMaskedLM.from_pretrained(model_name)\n",
            "\n",
            "print('Downloading Dataset...')\n"
          ] + dataset_code + [
            "\n",
            "def tokenize_function(examples):\n",
            "    return tokenizer(examples['text'], return_special_tokens_mask=True, truncation=True, max_length=512)\n",
            "\n",
            "print('Tokenizing the dataset...')\n",
            "tokenized_datasets = dataset.map(\n",
            "    tokenize_function, \n",
            "    batched=True, \n",
            "    num_proc=4, \n",
            "    remove_columns=dataset['train'].column_names\n",
            ")\n",
            "\n",
            "block_size = 128\n",
            "def group_texts(examples):\n",
            "    concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}\n",
            "    total_length = len(concatenated_examples[list(examples.keys())[0]])\n",
            "    total_length = (total_length // block_size) * block_size\n",
            "    result = {\n",
            "        k: [t[i : i + block_size] for i in range(0, total_length, block_size)]\n",
            "        for k, t in concatenated_examples.items()\n",
            "    }\n",
            "    return result\n",
            "\n",
            "print('Grouping text sequences...')\n",
            "lm_datasets = tokenized_datasets.map(\n",
            "    group_texts, \n",
            "    batched=True, \n",
            "    batch_size=1000, \n",
            "    num_proc=4\n",
            ")\n",
            "\n",
            "data_collator = DataCollatorForLanguageModeling(\n",
            "    tokenizer=tokenizer, \n",
            "    mlm_probability=0.15\n",
            ")\n",
            "\n",
            f"output_dir = '/content/drive/MyDrive/{output_model_name}-checkpoints'\n",
            "os.makedirs(output_dir, exist_ok=True)\n",
            "\n",
            "training_args = TrainingArguments(\n",
            "    output_dir=output_dir,\n",
            "    eval_strategy='epoch',\n",
            "    save_strategy='epoch',\n",
            "    learning_rate=2e-5,\n",
            "    num_train_epochs=5,\n",
            "    weight_decay=0.01,\n",
            "    per_device_train_batch_size=32,\n",
            "    per_device_eval_batch_size=32,\n",
            "    save_total_limit=2,\n",
            "    fp16=True,\n",
            ")\n",
            "\n",
            "trainer = Trainer(\n",
            "    model=model,\n",
            "    args=training_args,\n",
            "    train_dataset=lm_datasets['train'],\n",
            "    # Some datasets don't have validation split, use test if validation is missing\n",
            "    eval_dataset=lm_datasets['validation'] if 'validation' in lm_datasets else lm_datasets['test'],\n",
            "    data_collator=data_collator,\n",
            ")\n",
            "\n",
            "print('Starting Model Fine-Tuning on T4 GPU...')\n",
            "trainer.train()\n",
            "\n",
            "print(f'Training complete! Saving custom model to {output_dir}')\n",
            "trainer.save_model(output_dir)\n",
            "tokenizer.save_pretrained(output_dir)\n",
            "print('Done!')\n"
          ]
        },
        {
          "cell_type": "code",
          "execution_count": None,
          "metadata": {},
          "outputs": [],
          "source": [
            "from google.colab import files\n",
            "import shutil\n",
            "\n",
            "print('Zipping the final trained model from Google Drive...')\n",
            f"shutil.make_archive('{output_model_name}', 'zip', '/content/drive/MyDrive/{output_model_name}-checkpoints')\n",
            "\n",
            "print('Initiating download to your local machine...')\n",
            f"files.download('{output_model_name}.zip')\n"
          ]
        }
      ],
      "metadata": {
        "accelerator": "GPU",
        "colab": {
          "gpuType": "T4",
          "provenance": []
        },
        "kernelspec": {
          "display_name": "Python 3",
          "name": "python3"
        },
        "language_info": {
          "name": "python"
        }
      },
      "nbformat": 4,
      "nbformat_minor": 0
    }

# 1. AG News Notebook
ag_news_code = [
    "dataset = load_dataset('ag_news')\n",
    "print('Loaded AG News dataset!')\n"
]
with open("/home/akashadak300/Desktop2/Projects/humanify/ml-engine/train_ag_news_colab.ipynb", "w") as f:
    json.dump(get_notebook_json("AG News (Medium, Formal)", ag_news_code, "humanify-roberta-agnews"), f, indent=2)

# 2. BBC News Notebook
bbc_news_code = [
    "dataset = load_dataset('SetFit/bbc-news')\n",
    "print('Loaded BBC News dataset!')\n"
]
with open("/home/akashadak300/Desktop2/Projects/humanify/ml-engine/train_bbc_news_colab.ipynb", "w") as f:
    json.dump(get_notebook_json("BBC News (Light, Formal)", bbc_news_code, "humanify-roberta-bbc"), f, indent=2)

# 3. WikiText-103 Slice Notebook
wiki_slice_code = [
    "dataset = load_dataset('wikitext', 'wikitext-103-raw-v1')\n",
    "# Shard the dataset to only take 10% for much faster training\n",
    "dataset['train'] = dataset['train'].shard(num_shards=10, index=0)\n",
    "dataset['validation'] = dataset['validation'].shard(num_shards=10, index=0)\n",
    "print('Loaded WikiText-103 and sliced it to 10%!')\n"
]
with open("/home/akashadak300/Desktop2/Projects/humanify/ml-engine/train_wikitext_slice_colab.ipynb", "w") as f:
    json.dump(get_notebook_json("WikiText-103 Slice (Medium, Encyclopedia)", wiki_slice_code, "humanify-roberta-wiki10"), f, indent=2)

print("All 3 notebooks generated successfully!")
