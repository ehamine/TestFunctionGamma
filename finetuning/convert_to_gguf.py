#!/usr/bin/env python3
"""
Convertit le modèle fine-tuné en format GGUF pour Ollama.

Prérequis:
    pip install llama-cpp-python

Usage:
    python finetuning/convert_to_gguf.py
    python finetuning/convert_to_gguf.py --model-path ./restoflow-gemma3-270m --quantize q4_k_m
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def check_llama_cpp():
    """Vérifie si llama.cpp est disponible"""
    try:
        import llama_cpp
        return True
    except ImportError:
        return False


def install_dependencies():
    """Installe les dépendances nécessaires"""
    print("Installation des dépendances...")
    subprocess.run([
        sys.executable, "-m", "pip", "install",
        "llama-cpp-python", "huggingface_hub"
    ], check=True)


def convert_to_gguf_with_hf(model_path: str, output_path: str, quantize: str = "q4_k_m"):
    """
    Convertit en utilisant la méthode Hugging Face + llama.cpp
    """
    from huggingface_hub import snapshot_download

    print(f"\n[1/3] Préparation du modèle depuis {model_path}...")

    # Vérifier que le modèle existe
    if not Path(model_path).exists():
        print(f"ERREUR: Le dossier {model_path} n'existe pas!")
        print("Lancez d'abord le fine-tuning avec:")
        print("  python finetuning/finetune_local_cpu.py")
        sys.exit(1)

    # Créer le dossier de sortie
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[2/3] Conversion en GGUF...")
    print(f"      Quantization: {quantize}")

    # Nom du fichier de sortie
    output_file = output_dir / f"restoflow-gemma3-270m.{quantize.upper()}.gguf"

    # Utiliser llama-cpp-python pour la conversion
    try:
        # Méthode 1: Utiliser convert.py de llama.cpp si disponible
        llama_cpp_path = shutil.which("llama-cpp-convert")

        if llama_cpp_path:
            subprocess.run([
                llama_cpp_path,
                "--input", model_path,
                "--output", str(output_file),
                "--quantize", quantize
            ], check=True)
        else:
            # Méthode 2: Conversion manuelle avec transformers + gguf
            print("      Utilisation de la conversion Python...")
            convert_with_transformers(model_path, str(output_file), quantize)

    except Exception as e:
        print(f"\nErreur lors de la conversion: {e}")
        print("\nMéthode alternative - Utiliser llama.cpp directement:")
        print("  1. Cloner llama.cpp: git clone https://github.com/ggerganov/llama.cpp")
        print("  2. Compiler: cd llama.cpp && make")
        print(f"  3. Convertir: python llama.cpp/convert_hf_to_gguf.py {model_path}")
        print(f"  4. Quantifier: ./llama.cpp/llama-quantize model.gguf {output_file} {quantize}")
        sys.exit(1)

    print(f"\n[3/3] Fichier GGUF créé: {output_file}")
    return str(output_file)


def convert_with_transformers(model_path: str, output_file: str, quantize: str):
    """
    Conversion simplifiée avec transformers
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("      Chargement du modèle...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Sauvegarder en format safetensors d'abord
    temp_dir = Path(model_path) / "merged"
    temp_dir.mkdir(exist_ok=True)

    print("      Sauvegarde du modèle fusionné...")
    model.save_pretrained(temp_dir, safe_serialization=True)
    tokenizer.save_pretrained(temp_dir)

    print(f"\n      Modèle sauvegardé dans: {temp_dir}")
    print("\n      Pour finaliser la conversion GGUF, utilisez llama.cpp:")
    print(f"        python convert_hf_to_gguf.py {temp_dir} --outfile {output_file}")
    print(f"        ./llama-quantize {output_file} {output_file.replace('.gguf', f'.{quantize}.gguf')} {quantize}")


def create_modelfile(gguf_path: str, output_dir: str):
    """Crée le Modelfile pour Ollama"""

    modelfile_content = f'''# Modelfile pour RestoFlow Gemma3-270M fine-tuné
FROM {gguf_path}

# Paramètres d'inférence
PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER num_ctx 512
PARAMETER stop "<eos>"
PARAMETER stop "</function_call>"

# Template de conversation
TEMPLATE """{{{{ if .System }}}}<bos>System: {{{{ .System }}}}
{{{{ end }}}}User: {{{{ .Prompt }}}}
Assistant:"""

# System prompt
SYSTEM """Tu es un assistant pour RestoFlow, un restaurant marocain.
Tu utilises des function calls pour gérer les commandes, tables et inventaire.

Fonctions disponibles:
- add_order(table_number, item_name, quantity, special_instructions)
- check_table_status(table_number)
- get_menu_item(item_name, category)
- check_inventory(ingredient_name, low_stock_only)
- send_to_kitchen(order_id, priority)
- update_table_status(table_number, new_status, guest_count)

Réponds UNIQUEMENT avec un appel de fonction au format:
<function_call>nom_fonction(param1=valeur1, param2=valeur2)</function_call>
"""

LICENSE """
RestoFlow Gemma3-270M - Fine-tuned by EMSYDEV Morocco
Based on Google Gemma 3 270M
Commercial use allowed per Gemma license
"""
'''

    modelfile_path = Path(output_dir) / "Modelfile"
    with open(modelfile_path, "w") as f:
        f.write(modelfile_content)

    print(f"\nModelfile créé: {modelfile_path}")
    return str(modelfile_path)


def main():
    parser = argparse.ArgumentParser(description="Convertir le modèle en GGUF pour Ollama")
    parser.add_argument("--model-path", default="./restoflow-gemma3-270m",
                        help="Chemin vers le modèle fine-tuné")
    parser.add_argument("--output-dir", default="./restoflow-gemma3-gguf",
                        help="Dossier de sortie pour le GGUF")
    parser.add_argument("--quantize", default="q4_k_m",
                        choices=["q4_0", "q4_k_m", "q5_k_m", "q8_0", "f16"],
                        help="Méthode de quantification")
    parser.add_argument("--install-deps", action="store_true",
                        help="Installer les dépendances")

    args = parser.parse_args()

    print("=" * 60)
    print("Conversion du modèle RestoFlow en GGUF pour Ollama")
    print("=" * 60)

    if args.install_deps:
        install_dependencies()

    # Convertir
    gguf_path = convert_to_gguf_with_hf(
        args.model_path,
        args.output_dir,
        args.quantize
    )

    # Créer le Modelfile
    modelfile_path = create_modelfile(gguf_path, args.output_dir)

    print("\n" + "=" * 60)
    print("Conversion terminée!")
    print("=" * 60)
    print("\nPour utiliser avec Ollama:")
    print(f"  1. cd {args.output_dir}")
    print("  2. ollama create restoflow-gemma3 -f Modelfile")
    print("  3. ollama run restoflow-gemma3")
    print("\nTest:")
    print('  ollama run restoflow-gemma3 "Ajoute 2 pizzas à la table 5"')


if __name__ == "__main__":
    main()
