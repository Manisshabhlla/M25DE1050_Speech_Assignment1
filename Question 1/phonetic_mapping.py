import torch
import soundfile as sf
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from utils import rmse

processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")

def get_transcription(audio_path):
    """
    Takes an audio file path and returns the transcription as string.
    """
    signal, sr = sf.read(audio_path)
    
    input_values = processor(signal, sampling_rate=sr, return_tensors="pt").input_values
    
    with torch.no_grad():
        logits = model(input_values).logits
    
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription_text = processor.decode(predicted_ids[0])
    
    return transcription_text

def compute_rmse(pred_boundaries, true_boundaries):
    return rmse(pred_boundaries, true_boundaries)