                    SU_Assignment1 – Speech Processing & Ethical AI


This repository contains implementations for Question 1, Question 2, and Question 3 of SU_Assignment1. It provides code, results, and visualizations for multi-stage speech processing, speaker recognition, and ethical audio auditing.

Requirements
            numpy>=1.24
            scipy>=1.11
            matplotlib>=3.8
            torch>=2.1
            torchaudio>=2.1
            transformers>=4.50
            soundfile>=0.12
            pandas>=2.1
            tqdm>=4.66

Install dependencies via:
    pip install -r requirements.txt

Folder Structure
    q1/
    ├── run_all.py             
    ├── mfcc_manual.py         
    ├── leakage_snr.py         
    ├── voiced_unvoiced.py      
    ├── phonetic_mapping.py     
    ├── plot_results.py 
    ├── utils.py    
    ├── data/                                   # all dataset 
    ├── results/                                # output         
    ├── graphs/                                 # output graphs
    └── q1_report.pdf

    q2/
    ├── train.py
    ├── dataset.py
    ├── data/                                   # all dataset
    ├── model.py                
    ├── eval.py                 
    ├── configs/                
    ├── results/                                # output                       
    └── q2_report.pdf 

    q3/
    ├── audit.py                                        
    ├── privacymodule.py                                
    ├── pp_demo.py              
    ├── train_fair.py  
    ├── data/                                   # all dataset
    ├── audit_commonvoice/                      # output
              └── commonvoice_hi_audio.csv      
    ├── evaluation_scripts/
              ├── dnsmos_eval.py
              └── fad_eval.py
    ├── plots_commonvoice/                      # output graphs
              ├── audio_plots.pdf
              ├── cv_hindi_fairness_plot.pdf 
              └── fairness_plot.pdf
    ├── examples/transformed                     # output files           
    └── q3_report.pdf         
├──Readme.md
└── requirements.txt        

==============================================================
Question 1 – Multi-Stage Cepstral Feature Extraction & Phoneme Boundary Detection

Objective: Implement a full MFCC/cepstrum pipeline and detect voiced/unvoiced regions. Align detected boundaries with Wav2Vec2 predictions and compute RMSE.

How to Run:

1. Place your audio dataset in: data/test-clean/

with subfolders like data/test-clean/61/70968/*.flac.

2. Run the pipeline:
        cd q1
        python run_all.py
3. Outputs:
        results/ → CSVs: MFCC shapes, spectral leakage, voiced/unvoiced counts, RMSE
        graphs/ → PNG visualizations: MFCC heatmaps, leakage comparison, segmentation, RMSE plots
        Terminal → logs of processing and Wav2Vec2 transcription
4. Dataset: LibriSpeech (Subset used for testing)
   Source: [Kaggle: Librispeech](https://www.kaggle.com/datasets/yasiashpot/librispeech)

==============================================================

Question 2 – Paper Implementation: Speaker Recognition

Objective: Reproduce or reduce-reproduce the method in Disentangled Representation Learning for Environment-agnostic Speaker Recognition.

1. Contents:

        train.py → Training script
        eval.py → Evaluation script
        configs/ → Experiment configuration files
        results/ → Metrics, plots, tables
        review.pdf → Critical technical review of the paper
        q2_readme.md → Instructions for running Q2 experiments

2. How to Run:

cd q2
        python train.py --config configs/config.yaml
        python eval.py --checkpoint results/checkpoint_epoch1.pt

Plots and metrics will appear in results/.

3. Dataset: LibriSpeech (Subset used for training and evaluation)
   Source: [Kaggle: Librispeech](https://www.kaggle.com/datasets/yasiashpot/librispeech)
==============================================================
Question 3 – Ethical Auditing & Privacy-Preserving AI

Objective: Audit audio datasets for demographic biases and implement a privacy-preserving transformation module while maintaining ASR accuracy.

1. Contents:

        audit.py → Dataset bias audit (gender, age, dialect)
        privacymodule.py → Audio transformation module
        pp_demo.py → Demonstration of privacy-preserving transformations
        train_fair.py → Training with fairness-aware loss
        evaluation_scripts/ → Scripts to compute FAD / DNSMOS metrics
        examples/ → Sample audio inputs and outputs
        q3_report.pdf → Ethical auditing report

2. How to Run:

        cd q3
        python audit.py
        python pp_demo.py
        python train_fair.py

Results, plots, and evaluation metrics are saved in the respective folders.

3. Dataset: Mozilla Common Voice (Hindi)
   Source: [Mozilla Common Voice Hindi](https://datacollective.mozillafoundation.org/datasets/cmn2cxzy701iumm077t5ayw0e)
==============================================================

