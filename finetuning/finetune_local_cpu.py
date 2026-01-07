#!/usr/bin/env python3
"""
Fine-tuning local de Gemma 3 270M sur CPU pour RestoFlow
Temps estimé: 1-2 heures sur CPU moderne

Usage:
    python finetuning/finetune_local_cpu.py
    python finetuning/finetune_local_cpu.py --epochs 3 --batch-size 4
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Forcer CPU avant d'importer torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

# ============= Configuration =============

MODEL_NAME = "google/gemma-3-270m-it"  # Gemma 3 270M instruction-tuned
OUTPUT_DIR = "./restoflow-gemma3-270m"
MAX_LENGTH = 256  # Réduit pour CPU

# LoRA config (optimisée pour CPU)
LORA_CONFIG = {
    "r": 8,  # Rank réduit pour CPU
    "lora_alpha": 16,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": TaskType.CAUSAL_LM,
}


def format_function_call(func: dict) -> str:
    """Formate un appel de fonction en string"""
    name = func["name"]
    args = func.get("arguments", {})
    args_str = ", ".join(f"{k}={repr(v)}" for k, v in args.items())
    return f"{name}({args_str})"


def load_and_format_data(train_path: str, val_path: str = None):
    """Charge et formate les données d'entraînement"""

    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    val_data = []
    if val_path and Path(val_path).exists():
        with open(val_path, "r", encoding="utf-8") as f:
            val_data = json.load(f)

    def format_example(ex):
        user_query = ex["messages"][0]["content"]
        func_call = ex["messages"][1]["tool_calls"][0]["function"]
        func_str = format_function_call(func_call)

        # Format de conversation
        text = f"User: {user_query}\nAssistant: <function_call>{func_str}</function_call>"
        return {"text": text}

    train_formatted = [format_example(ex) for ex in train_data]
    val_formatted = [format_example(ex) for ex in val_data] if val_data else []

    return train_formatted, val_formatted


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Gemma 3 270M on CPU")
    parser.add_argument("--epochs", type=int, default=2, help="Nombre d'epochs")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR, help="Dossier de sortie")
    args = parser.parse_args()

    print("=" * 60)
    print("Fine-tuning Gemma 3 270M sur CPU - RestoFlow")
    print("=" * 60)

    # Vérifier CPU
    device = "cpu"
    print(f"\n✓ Device: {device}")
    print(f"✓ Threads disponibles: {torch.get_num_threads()}")

    # Optimiser pour CPU
    torch.set_num_threads(os.cpu_count())
    print(f"✓ Threads utilisés: {torch.get_num_threads()}")

    # ============= Charger le modèle =============
    print(f"\n[1/5] Chargement du modèle {MODEL_NAME}...")
    print("      (Téléchargement initial: ~550 MB)")

    start_time = time.time()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,  # float32 pour CPU
        low_cpu_mem_usage=True,
    )

    print(f"      Modèle chargé en {time.time() - start_time:.1f}s")
    print(f"      Paramètres totaux: {sum(p.numel() for p in model.parameters()):,}")

    # ============= Appliquer LoRA =============
    print("\n[2/5] Application de LoRA...")

    # Préparer le modèle pour l'entraînement
    model.enable_input_require_grads()

    lora_config = LoraConfig(**LORA_CONFIG)
    model = get_peft_model(model, lora_config)

    # S'assurer que les paramètres LoRA sont entraînables
    for name, param in model.named_parameters():
        if "lora" in name.lower():
            param.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"      Paramètres entraînables: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")

    # ============= Charger les données =============
    print("\n[3/5] Chargement des données...")

    script_dir = Path(__file__).parent
    train_path = script_dir / "train_data.json"
    val_path = script_dir / "val_data.json"

    train_formatted, val_formatted = load_and_format_data(train_path, val_path)

    print(f"      Train: {len(train_formatted)} exemples")
    print(f"      Val: {len(val_formatted)} exemples")

    # Tokenizer les données
    def tokenize_function(examples):
        tokens = tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
            return_tensors=None,
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    train_dataset = Dataset.from_list(train_formatted)
    train_dataset = train_dataset.map(
        tokenize_function,
        remove_columns=["text"],
        desc="Tokenizing train"
    )

    val_dataset = None
    if val_formatted:
        val_dataset = Dataset.from_list(val_formatted)
        val_dataset = val_dataset.map(
            tokenize_function,
            remove_columns=["text"],
            desc="Tokenizing val"
        )

    # ============= Configuration training =============
    print("\n[4/5] Configuration de l'entraînement...")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        logging_steps=10,
        save_steps=100,
        eval_strategy="steps" if val_dataset else "no",
        eval_steps=50 if val_dataset else None,
        save_total_limit=2,
        load_best_model_at_end=True if val_dataset else False,
        fp16=False,  # Pas de fp16 sur CPU
        bf16=False,
        optim="adamw_torch",
        no_cuda=True,
        dataloader_num_workers=0,  # Évite les problèmes de multiprocessing
        report_to="none",
        gradient_checkpointing=False,  # Désactivé pour compatibilité LoRA
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    # ============= Entraînement =============
    print("\n[5/5] Début de l'entraînement...")
    print("=" * 60)
    print(f"      Epochs: {args.epochs}")
    print(f"      Batch size: {args.batch_size}")
    print(f"      Gradient accumulation: 8")
    print(f"      Learning rate: {args.lr}")
    print("=" * 60)
    print("\n⏳ Cela peut prendre 1-2 heures sur CPU...")
    print("   (Vous pouvez suivre la progression ci-dessous)\n")

    start_train = time.time()
    trainer.train()
    train_duration = time.time() - start_train

    # ============= Sauvegarder =============
    print("\n" + "=" * 60)
    print("Sauvegarde du modèle...")

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"\n✅ Fine-tuning terminé!")
    print(f"   Durée: {train_duration/60:.1f} minutes")
    print(f"   Modèle sauvegardé dans: {args.output_dir}")

    # ============= Test rapide =============
    print("\n" + "=" * 60)
    print("Test rapide du modèle...")
    print("=" * 60)

    model.eval()

    test_queries = [
        "Ajoute 2 pizzas à la table 5",
        "C'est quoi le statut de la table 7?",
        "Il reste combien de mozzarella?",
    ]

    for query in test_queries:
        prompt = f"User: {query}\nAssistant:"
        inputs = tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response.split("Assistant:")[-1].strip()

        print(f"\n>>> {query}")
        print(f"    {response}")

    print("\n" + "=" * 60)
    print("Prochaine étape: Convertir en GGUF pour Ollama")
    print("   python finetuning/convert_to_gguf.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
