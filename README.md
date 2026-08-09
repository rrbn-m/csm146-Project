M146 Final Project README
Authors: Jennifer Yamashita and Ruben Meza

Part A: PAWS Sentence-Pair Classification
Requirements: 
Run this cell at the top of the notebook before anything else:

pip install  datasets transformers accelerate sentence-transformers...

A GPU runtime is required -- go to Runtime -> Change runtime type -> T4 GPU.
The fine-tuning and prompting sections will time out on CPU.

The project is a single Google Colab notebook. Run the cells in order from top to bottom. Each section is labeled with a header comment. 

Section Order:
Imports and setup -- installs, imports, device check 
Data loading -- loads PAWS via HuggingFace Datasets into the variable paws
A.1 -- Data analysis -- statistics, Jaccard histograms, no model needed
A.2 -- Bi-encoder -- encodes sentences, trains Logistic Regression, reports results and Cross-encoder -- fine-tunes DistilBERT
A.3 -- LLM prompting -- loads Qwen2.5-3B-Instruct, runs zero-shot/few-shot on 200 examples

Part B: GSM8K Reasoning with Qwen2.5-1.5B-Instruct
Requirements:
Run these cells at the top of the notebook before anything else: 

!pip install transformers datasets peft trl accelerate -q 
!pip install --upgrade torchao -q 

A GPU runtime is required -- go to Runtime -> Change runtime type ->  T4 GPU (A100 recommended if available). The LoRA fine-tuning and evaluation sections will time out on CPU. 
Note: After installing/upgrading torchao, you may need to restart the runtime (Runtime -> Restart session), then run all cells from the top.

The project is a single Google Colab notebook. Run the cells in order from top to bottom. Each section is labeled with a header. 

Section order:
Setup -- installs, imports, loads Qwen2.5-1.5B-Instruct model and tokenizer
Data loading -- loads GSM8K via HuggingFace Datasets into the variable dataset; defines the fixed 100-question test_subset
B.1 -- Baseline -- evaluates the base model on 100 test questions
B.2 -- Failure analysis -- inspects incorrect base-model outputs
B.3 / B.4 -- LoRA writeup and parameter counts -- hyperparameter discussion and trainable-parameter count
B.5 -- LoRA fine-tuning (1,000 examples) -- trains and evaluates
B.6 / B.7 -- Scaling to 2,000 examples -- hypothesis, training, evaluation, and accuracy-vs-data plot
B.8 / B.9 -- Qualitative analysis -- base vs SFT comparison and persisting failure modes
B.10 / B.11 -- Few-shot prompting -- 3-shot evaluation on base and SFT models, with analysis
All experiments use greedy decoding, a fixed system prompt, a fixed 100-question test subset, and a consistent "Answer: " extraction rule for comparability across runs. 
