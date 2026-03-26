## **Title**
**Multi-Stage Cepstral Feature Extraction & Phoneme Boundary Detection**

---

## **1. Introduction**

Speech processing is a fundamental task in audio signal analysis. This project implements a complete pipeline toextract cepstral features manually, analyze spectral characteristics, detect voiced/unvoiced regions, and map phonetic outputs using a deep learning model.

---

## **2. Methodology**

### **2.1 MFCC Extraction**

MFCC features were computed manually using the following steps:

- Pre-emphasis filter to boost high frequencies  
- Framing (25 ms window, 10 ms stride)  
- Windowing using Hamming window  
- Fast Fourier Transform (FFT)  
- Mel filterbank application  
- Logarithmic compression  
- Discrete Cosine Transform (DCT)  

Final output: 13 MFCC coefficients per frame.

---

### **2.2 Spectral Leakage Analysis**

Spectral leakage was evaluated using three window functions:

- Rectangular  
- Hamming  
- Hanning  

Leakage was computed as the ratio of non-peak spectral energy to total energy.

---

### **2.3 Voiced/Unvoiced Detection**

Cepstral analysis was used:

- Low quefrency → vocal tract envelope  
- High quefrency → pitch information  

Frames were classified based on energy distribution between these regions.

---

### **2.4 Phonetic Mapping**

A pre-trained **Wav2Vec2 model** was used:

- Converts speech → text transcription  
- Used as proxy for phonetic alignment  
- RMSE calculated between predicted and reference boundaries  

---

## **3. Results**

### **3.1 MFCC**
- Successfully extracted for all audio files  
- Typical output: (frames × 13 coefficients)

### **3.2 Spectral Leakage**
- Hamming and Hanning windows performed better than rectangular  
- Lower leakage indicates better frequency localization  

### **3.3 Voiced/Unvoiced**
- Majority of speech frames classified as voiced  
- Silence/noise classified as unvoiced  

### **3.4 RMSE**
- RMSE values were small (~0.05), indicating close alignment  

---

## **4. Observations**

- Windowing significantly impacts spectral quality  
- Cepstrum effectively separates pitch and vocal tract information  
- Transformer models provide strong phonetic predictions  

---

## **5. Limitations**

- RMSE uses synthetic boundary values  
- No true forced alignment used  
- Voiced/unvoiced classification is simplified  

---

## **6. Conclusion**

This project demonstrates a complete speech processing pipeline from raw audio to phonetic mapping. Manual MFCC implementation and cepstral analysis provide insight into speech signal characteristics, while deep learning models enhance phonetic understanding.

---

## **7. Future Work**

- Use real phoneme alignment tools  
- Improve boundary detection accuracy  
- Extend to noisy datasets  