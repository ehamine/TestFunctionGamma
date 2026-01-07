#!/usr/bin/env python3
"""
Fine-tuning de FunctionGemma pour RestoFlow
Utilise PEFT (LoRA) pour un entraînement efficace.

Usage:
    # Sur Google Colab ou machine avec GPU
    python finetune_functiongemma.py

    # Avec Unsloth (plus rapide)
    python finetune_functiongemma.py --use-unsloth
"""

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)


# ============= Configuration =============

MODEL_ID = "google/gemma-2b"  # Base model (FunctionGemma est basé sur Gemma 2B)
OUTPUT_DIR = "./restoflow-functiongemma"
MAX_LENGTH = 512

# LoRA Configuration
LORA_CONFIG = {
    "r": 16,  # Rank
    "lora_alpha": 32,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": TaskType.CAUSAL_LM,
}

# Training Configuration
TRAINING_CONFIG = {
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,
    "per_device_eval_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "warmup_ratio": 0.1,
    "logging_steps": 10,
    "save_steps": 100,
    "eval_steps": 100,
    "fp16": True,  # Mixed precision
    "optim": "adamw_torch",
    "weight_decay": 0.01,
}


def load_data(train_path: str, val_path: str) -> tuple:
    """Charge les données d'entraînement"""
    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    with open(val_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    return train_data, val_data


def format_function_call(func_call: dict) -> str:
    """Formate un appel de fonction en texte"""
    name = func_call["name"]
    args = func_call.get("arguments", {})
    args_str = ", ".join(f"{k}={repr(v)}" for k, v in args.items())
    return f"{name}({args_str})"


def format_example(example: dict, tokenizer) -> dict:
    """
    Formate un exemple pour l'entraînement.

    Format:
    <bos>User: {query}
    Assistant: <function_call>{function}({args})</function_call><eos>
    """
    messages = example["messages"]
    user_msg = messages[0]["content"]
    tool_call = messages[1]["tool_calls"][0]["function"]

    func_str = format_function_call(tool_call)

    # Format de conversation
    prompt = f"User: {user_msg}\nAssistant: "
    response = f"<function_call>{func_str}</function_call>"

    full_text = prompt + response

    # Tokenize
    tokenized = tokenizer(
        full_text,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        return_tensors="pt"
    )

    # Labels (masquer le prompt, garder seulement la réponse)
    labels = tokenized["input_ids"].clone()
    prompt_len = len(tokenizer.encode(prompt, add_special_tokens=False))
    labels[0, :prompt_len] = -100  # Ignorer le prompt dans le loss

    return {
        "input_ids": tokenized["input_ids"].squeeze(),
        "attention_mask": tokenized["attention_mask"].squeeze(),
        "labels": labels.squeeze(),
    }


def prepare_dataset(data: list, tokenizer) -> Dataset:
    """Prépare le dataset pour l'entraînement"""

    def process_fn(examples):
        results = {"input_ids": [], "attention_mask": [], "labels": []}

        for ex in examples["messages"]:
            formatted = format_example({"messages": ex}, tokenizer)
            results["input_ids"].append(formatted["input_ids"])
            results["attention_mask"].append(formatted["attention_mask"])
            results["labels"].append(formatted["labels"])

        return results

    # Créer le dataset HuggingFace
    raw_dataset = Dataset.from_list(data)

    # Tokenize
    tokenized = raw_dataset.map(
        lambda ex: format_example(ex, tokenizer),
        remove_columns=raw_dataset.column_names
    )

    return tokenized


def train_with_peft(
    train_data: list,
    val_data: list,
    output_dir: str = OUTPUT_DIR,
    use_unsloth: bool = False
):
    """
    Entraîne le modèle avec PEFT (LoRA).
    """
    print("=" * 60)
    print("Fine-tuning FunctionGemma pour RestoFlow")
    print("=" * 60)

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")

    if device == "cpu":
        print("⚠️  ATTENTION: Entraînement sur CPU sera très lent!")
        print("   Utilisez Google Colab ou une machine avec GPU.")

    # Charger le tokenizer
    print("\n[1/5] Chargement du tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Ajouter des tokens spéciaux pour les function calls
    special_tokens = ["<function_call>", "</function_call>"]
    tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

    # Charger le modèle
    print("[2/5] Chargement du modèle...")

    if use_unsloth:
        try:
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=MODEL_ID,
                max_seq_length=MAX_LENGTH,
                dtype=None,  # Auto-detect
                load_in_4bit=True,
            )

            model = FastLanguageModel.get_peft_model(
                model,
                r=LORA_CONFIG["r"],
                target_modules=LORA_CONFIG["target_modules"],
                lora_alpha=LORA_CONFIG["lora_alpha"],
                lora_dropout=LORA_CONFIG["lora_dropout"],
                bias=LORA_CONFIG["bias"],
            )
            print("   Utilisation de Unsloth (optimisé)")
        except ImportError:
            print("   Unsloth non disponible, utilisation de PEFT standard")
            use_unsloth = False

    if not use_unsloth:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
        )

        # Resize embeddings pour les nouveaux tokens
        model.resize_token_embeddings(len(tokenizer))

        # Préparer pour l'entraînement
        model = prepare_model_for_kbit_training(model)

        # Appliquer LoRA
        lora_config = LoraConfig(**LORA_CONFIG)
        model = get_peft_model(model, lora_config)

    # Afficher les paramètres entraînables
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Paramètres entraînables: {trainable_params:,} / {total_params:,}")
    print(f"   Ratio: {100 * trainable_params / total_params:.2f}%")

    # Préparer les datasets
    print("[3/5] Préparation des données...")
    train_dataset = prepare_dataset(train_data, tokenizer)
    val_dataset = prepare_dataset(val_data, tokenizer)
    print(f"   Train: {len(train_dataset)} exemples")
    print(f"   Validation: {len(val_dataset)} exemples")

    # Configuration de l'entraînement
    print("[4/5] Configuration de l'entraînement...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=TRAINING_CONFIG["num_train_epochs"],
        per_device_train_batch_size=TRAINING_CONFIG["per_device_train_batch_size"],
        per_device_eval_batch_size=TRAINING_CONFIG["per_device_eval_batch_size"],
        gradient_accumulation_steps=TRAINING_CONFIG["gradient_accumulation_steps"],
        learning_rate=TRAINING_CONFIG["learning_rate"],
        warmup_ratio=TRAINING_CONFIG["warmup_ratio"],
        logging_steps=TRAINING_CONFIG["logging_steps"],
        save_steps=TRAINING_CONFIG["save_steps"],
        eval_steps=TRAINING_CONFIG["eval_steps"],
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        fp16=TRAINING_CONFIG["fp16"] and device == "cuda",
        optim=TRAINING_CONFIG["optim"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
        report_to="tensorboard",
        logging_dir=f"{output_dir}/logs",
    )

    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    # Entraînement
    print("[5/5] Début de l'entraînement...")
    print("=" * 60)

    trainer.train()

    # Sauvegarder
    print("\n" + "=" * 60)
    print("Sauvegarde du modèle...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"\n✅ Modèle sauvegardé dans: {output_dir}")
    print("\nPour convertir en GGUF pour Ollama:")
    print(f"  python convert_to_gguf.py --model-path {output_dir}")

    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Fine-tune FunctionGemma")
    parser.add_argument("--train-data", default="train_data.json",
                        help="Chemin vers les données d'entraînement")
    parser.add_argument("--val-data", default="val_data.json",
                        help="Chemin vers les données de validation")
    parser.add_argument("--output-dir", default=OUTPUT_DIR,
                        help="Dossier de sortie")
    parser.add_argument("--use-unsloth", action="store_true",
                        help="Utiliser Unsloth (plus rapide)")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Nombre d'epochs")

    args = parser.parse_args()

    # Mise à jour de la config
    TRAINING_CONFIG["num_train_epochs"] = args.epochs

    # Chemins
    script_dir = Path(__file__).parent
    train_path = script_dir / args.train_data
    val_path = script_dir / args.val_data

    # Charger les données
    print(f"Chargement des données...")
    print(f"  Train: {train_path}")
    print(f"  Val: {val_path}")

    train_data, val_data = load_data(train_path, val_path)

    # Entraîner
    train_with_peft(
        train_data=train_data,
        val_data=val_data,
        output_dir=args.output_dir,
        use_unsloth=args.use_unsloth
    )


if __name__ == "__main__":
    main()
