from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model
import torch
import json
from datasets import Dataset
import datetime
import os


# --- Modell- und Trainings-Konfiguration ---
EPOCHS = 5
BATCH_SIZE = 4
GAS = 8
MAX_SEQ_LENGTH = 4096

model_name = "a_b_c"

# Speicher-Optimierung
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

model = AutoModelForCausalLM.from_pretrained(
    model_name, device_map="auto", torch_dtype=torch.bfloat16,
)

tokenizer = AutoTokenizer.from_pretrained(model_name)

# Pad-Token setzen (kein resize nötig)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.pad_token_id

print(f"pad_token: {tokenizer.pad_token} (id={tokenizer.pad_token_id})")
print(f"eos_token: {tokenizer.eos_token} (id={tokenizer.eos_token_id})")


# ============================================================
# NEU: Gradient Checkpointing aktivieren (spart ~40% VRAM)
# ============================================================
model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)

# Alle Basis-Parameter einfrieren
for param in model.parameters():
    param.requires_grad = False

print(f"VRAM nach Modell-Laden: {torch.cuda.memory_allocated() / 1024**3:.1f} GB")


# ============================================================
# Completion-Only: Assistant-Header automatisch ermitteln
# ============================================================
test_messages = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "U"},
    {"role": "assistant", "content": "A"},
]

prompt_only_text = tokenizer.apply_chat_template(
    test_messages[:2], tokenize=False, add_generation_prompt=True
)
full_text = tokenizer.apply_chat_template(
    test_messages, tokenize=False, add_generation_prompt=False
)

print(f"Prompt-only endet mit:\n  ...{repr(prompt_only_text[-80:])}")
print(f"Full Text endet mit:\n  ...{repr(full_text[-80:])}")

prompt_tokens = tokenizer.encode(prompt_only_text, add_special_tokens=False)
full_tokens = tokenizer.encode(full_text, add_special_tokens=False)

print(f"\nPrompt-only: {len(prompt_tokens)} Tokens")
print(f"Full:        {len(full_tokens)} Tokens")

match_length = 0
for i in range(min(len(prompt_tokens), len(full_tokens))):
    if prompt_tokens[i] == full_tokens[i]:
        match_length = i + 1
    else:
        break

print(f"Gemeinsame Tokens: {match_length} von {len(prompt_tokens)} Prompt-Tokens")

eot_id = tokenizer.eos_token_id

last_eot_in_prompt = None
for i in range(len(prompt_tokens) - 1, -1, -1):
    if prompt_tokens[i] == eot_id:
        last_eot_in_prompt = i
        break

if last_eot_in_prompt is not None:
    ASSISTANT_HEADER = prompt_tokens[last_eot_in_prompt + 1:]
    print(f"\nAssistant-Header (nach letztem eot_id bei Pos {last_eot_in_prompt}):")
    print(f"  Token-IDs: {ASSISTANT_HEADER}")
    print(f"  Decoded: {repr(tokenizer.decode(ASSISTANT_HEADER))}")
else:
    print("\nKein eot_id im Prompt gefunden, verwende Fallback...")
    ASSISTANT_HEADER = prompt_tokens[-4:]
    print(f"  Fallback Token-IDs: {ASSISTANT_HEADER}")
    print(f"  Decoded: {repr(tokenizer.decode(ASSISTANT_HEADER))}")


# Verifizierung
def find_all_subsequences(token_list, sub_list):
    if not sub_list:
        return []
    positions = []
    for i in range(len(token_list) - len(sub_list) + 1):
        if token_list[i:i + len(sub_list)] == sub_list:
            positions.append(i)
    return positions


verify_messages = [
    {"role": "system", "content": "Du bist ein Assistent."},
    {"role": "user", "content": "Was ist 1+1?"},
    {"role": "assistant", "content": "print(1+1)"},
]
verify_text = tokenizer.apply_chat_template(
    verify_messages, tokenize=False, add_generation_prompt=False
)
verify_tokens = tokenizer.encode(verify_text, add_special_tokens=False)

positions = find_all_subsequences(verify_tokens, ASSISTANT_HEADER)
print(f"\nVerifizierung mit echtem Beispiel:")
print(f"  Header gefunden an Positionen: {positions}")

if positions:
    last_pos = positions[-1]
    completion_start = last_pos + len(ASSISTANT_HEADER)
    completion_text = tokenizer.decode(verify_tokens[completion_start:])
    prompt_text = tokenizer.decode(verify_tokens[:completion_start])

    print(f"  Prompt endet mit: ...{repr(prompt_text[-60:])}")
    print(f"  Completion: {repr(completion_text)}")

    assert "print(1+1)" in completion_text, \
        f"Code nicht im Completion-Teil! Got: {repr(completion_text)}"
    assert "Was ist 1+1" not in completion_text, \
        "User-Frage ist im Completion-Teil!"

    print(f"  [OK] Korrekt: Nur der Code wird trainiert!")
else:
    raise ValueError(
        f"[ERROR] Header {ASSISTANT_HEADER} nicht in Verify-Tokens gefunden!\n"
        f"Bitte manuell pruefen."
    )

print(f"\n{'='*50}")
print(f"  ASSISTANT_HEADER = {ASSISTANT_HEADER}")
print(f"  Decoded: {repr(tokenizer.decode(ASSISTANT_HEADER))}")
print(f"{'='*50}")


# ============================================================
# LoRA Config & Anwendung
# ============================================================
peft_config = LoraConfig(
    r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    bias="none",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

print(f"VRAM nach LoRA: {torch.cuda.memory_allocated() / 1024**3:.1f} GB")


# --- PROMPTS ---
code_gen_system_prompt = """Du bist ein Python-Code-Generator. Deine einzige Aufgabe ist es, eine Frage zu einem JSON-Objekt mit Python-Code zu beantworten.

Regeln:
- NUR CODE: Deine Antwort darf AUSSCHLIESSLICH Python-Code enthalten.
- KEINE ERKLÄRUNGEN: Füge KEINE Erklärungen, Einleitungen, Kommentare oder Beispiel-Ausgaben hinzu.
- KEIN MARKDOWN: Gib den Code als reinen Text aus, ohne Markdown-Formatierung wie ```python.
- GIB DAS ERGEBNIS IMMER MIT print() AUS.
"""

code_gen_user_prompt_template = """
### Titel der Tabelle
{table_title}

### JSON Datenstruktur und Beispiel(e)
{json_blueprint}

### Globale Filter (falls vorhanden)
{global_filters}

### Frage
{user_question}
"""


# ============================================================
# Datenverarbeitung: JSON → Messages → Chat-Template → Text
# ============================================================
def create_unified_prompts_from_batch(examples):
    all_messages = []
    for i, json_string in enumerate(examples["text"]):
        if not json_string:
            continue
        try:
            parsed_line = json.loads(json_string)
        except json.JSONDecodeError:
            print(f"WARNUNG: Zeile {i} ist kein valides JSON, wird übersprungen.")
            continue

        user_question = parsed_line.get("question")
        assistant_code = parsed_line.get("code")
        table_title = parsed_line.get("title")
        json_blueprint = parsed_line.get("json_blueprint")
        global_filters = parsed_line.get("global_filters", "")
        if not all([user_question, assistant_code, table_title, json_blueprint]):
            print(f"WARNUNG: Zeile {i} fehlen benötigte Daten, wird übersprungen.")
            continue

        json_title_str = json.dumps(table_title, ensure_ascii=False)
        json_blueprint_str = json.dumps(json_blueprint, ensure_ascii=False, indent=2)

        user_content = code_gen_user_prompt_template.format(
            table_title=json_title_str,
            json_blueprint=json_blueprint_str,
            user_question=user_question,
            global_filters=global_filters
        )

        messages = [
            {"role": "system", "content": code_gen_system_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_code},
        ]
        all_messages.append(messages)
    return {"messages": all_messages}


def apply_chat_template_batched(examples):
    texts = [
        tokenizer.apply_chat_template(
            message_list, tokenize=False, add_generation_prompt=False
        ) for message_list in examples["messages"]
    ]
    return {"text": texts}


# ============================================================
# Tokenisierung mit Completion-Only Label-Maskierung
# ============================================================
def tokenize_with_completion_only_labels(examples):
    all_input_ids = []
    all_attention_masks = []
    all_labels = []

    for text in examples["text"]:
        encoding = tokenizer(
            text,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding=False,
            add_special_tokens=False,
        )

        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]

        positions = find_all_subsequences(input_ids, ASSISTANT_HEADER)

        if positions:
            last_header_pos = positions[-1]
            completion_start = last_header_pos + len(ASSISTANT_HEADER)
            labels = [-100] * completion_start + input_ids[completion_start:]
        else:
            print(f"  [WARN] Kein Assistant-Header gefunden! "
                  f"Text: {text[:100]}...")
            labels = input_ids.copy()

        all_input_ids.append(input_ids)
        all_attention_masks.append(attention_mask)
        all_labels.append(labels)

    return {
        "input_ids": all_input_ids,
        "attention_mask": all_attention_masks,
        "labels": all_labels,
    }


# ============================================================
# Padding Collator
# ============================================================
class CompletionOnlyPaddingCollator:
    def __init__(self, pad_token_id, max_length=None):
        self.pad_token_id = pad_token_id
        self.max_length = max_length

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        if self.max_length:
            max_len = min(max_len, self.max_length)

        batch = {"input_ids": [], "attention_mask": [], "labels": []}

        for f in features:
            seq_len = min(len(f["input_ids"]), max_len)
            pad_len = max_len - seq_len

            batch["input_ids"].append(
                list(f["input_ids"][:seq_len]) + [self.pad_token_id] * pad_len
            )
            batch["attention_mask"].append(
                list(f["attention_mask"][:seq_len]) + [0] * pad_len
            )
            batch["labels"].append(
                list(f["labels"][:seq_len]) + [-100] * pad_len
            )

        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}


# ============================================================
# DATENLADEN
# ============================================================
base_path = "./datasets/"
train_data_file = os.path.join(base_path, "final_training_dataset_api_new.jsonl")
validation_data_file = os.path.join(base_path, "final_validation_dataset_api_new.jsonl")


def load_dataset_from_jsonl(file_path: str) -> Dataset:
    print(f"--- Lade Datensatz von: {file_path} ---")
    data_list = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data_list.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Warnung: Überspringe fehlerhafte JSON-Zeile in {file_path}")
    print(f"Datensatz geladen mit {len(data_list)} Beispielen.")
    dataset_dict = {'text': [json.dumps(item) for item in data_list]}
    return Dataset.from_dict(dataset_dict)


train_dataset_raw = load_dataset_from_jsonl(train_data_file)
eval_dataset_raw = load_dataset_from_jsonl(validation_data_file)
print(f"Datensätze geladen: {len(train_dataset_raw)} Train, {len(eval_dataset_raw)} Eval")


# ============================================================
# Pipeline
# ============================================================
def format_and_tokenize_dataset(ds: Dataset, name: str) -> Dataset:
    print(f"\n--- {name}: Erstelle Messages ---")
    ds = ds.map(create_unified_prompts_from_batch, batched=True,
                remove_columns=ds.column_names, num_proc=os.cpu_count())

    print(f"--- {name}: Wende Chat-Template an ---")
    ds = ds.map(apply_chat_template_batched, batched=True,
                remove_columns=["messages"], num_proc=os.cpu_count())

    print(f"--- {name}: Tokenisiere mit Completion-Only Labels ---")
    ds = ds.map(tokenize_with_completion_only_labels, batched=True,
                remove_columns=["text"], num_proc=os.cpu_count())

    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return ds


train_dataset = format_and_tokenize_dataset(train_dataset_raw, "Train")
eval_dataset = format_and_tokenize_dataset(eval_dataset_raw, "Validation")

train_dataset = train_dataset.shuffle(seed=42)
eval_dataset = eval_dataset.shuffle(seed=54)

print(f"\nFinale Größe: {len(train_dataset)} Train, {len(eval_dataset)} Eval")
print(f"Spalten: {train_dataset.column_names}")
print(f"Beispiel-Länge: {len(train_dataset[0]['input_ids'])} Tokens")

# Verifiziere Label-Maskierung
sample_labels = train_dataset[0]["labels"]
sample_ids = train_dataset[0]["input_ids"]
masked = (sample_labels == -100).sum().item()
unmasked = (sample_labels != -100).sum().item()
total = len(sample_labels)
print(f"\n--- LABEL-PRÜFUNG (Beispiel 0) ---")
print(f"Maskiert (Prompt): {masked} ({100*masked/total:.1f}%)")
print(f"Aktiv (Code):      {unmasked} ({100*unmasked/total:.1f}%)")
active_text = tokenizer.decode(sample_ids[sample_labels != -100])
print(f"Trainierter Text (erste 200 Zeichen):\n  {active_text[:200]}")
print(f"{'='*50}\n")


# ============================================================
# TRAINING
# ============================================================
is_bfloat16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

steps_per_epoch = len(train_dataset) // (BATCH_SIZE * GAS)
if steps_per_epoch == 0:
    steps_per_epoch = 1
print(f"BERECHNUNG: {len(train_dataset)} Beispiele, eff. Batch {BATCH_SIZE * GAS} "
      f"→ ~{steps_per_epoch} Schritte/Epoche")

training_args = TrainingArguments(
    output_dir="./models/output",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GAS,

    learning_rate=3e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    weight_decay=0.01,
    optim="paged_adamw_8bit",
    bf16=is_bfloat16_supported,
    fp16=not is_bfloat16_supported,

    logging_steps=25,
    eval_strategy="steps",
    save_strategy="steps",
    eval_steps=100,
    save_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    save_total_limit=2,
    seed=42,

    remove_unused_columns=False,
    dataloader_pin_memory=False,
    # Gradient Checkpointing ist bereits oben manuell aktiviert
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=CompletionOnlyPaddingCollator(
        pad_token_id=tokenizer.pad_token_id,
        max_length=MAX_SEQ_LENGTH,
    ),
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)

print(f"\nVRAM vor Training: {torch.cuda.memory_allocated() / 1024**3:.1f} GB")
print("\n--- Starte das Training... ---")
trainer.train()

# ============================================================
# SPEICHERN
# ============================================================
now = datetime.datetime.now()
timestamp_str_custom = now.strftime("%d-%b-%Y_%H-%M-%S")

print("\n--- Merging LoRA-Adapter in das Basis-Modell ---")
model = trainer.model.merge_and_unload()
print("Merge erfolgreich.")

output_dir = (
    f"./models/"
    f"{model_name.split('/')[-1]}_BALANCED_E{EPOCHS}_GAS{GAS}_"
    f"{timestamp_str_custom}_with_matplotlib"
)
print(f"\n--- Speichere in '{output_dir}' ---")

model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print(f"Modell und Tokenizer gespeichert in: {output_dir}")