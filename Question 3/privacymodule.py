import librosa
import soundfile as sf
import numpy as np

def transform_voice(input_file, output_file, target="female_young"):
    try:
        y, sr = librosa.load(input_file, sr=None)

        if y.size == 0 or not np.isfinite(y).all():
            return False

        max_val = np.max(np.abs(y))
        if max_val > 0:
            y = y / max_val

        if target == "female_young":
            pitch_shift = 5
            speed = 1.2
        elif target == "male_old":
            pitch_shift = -4
            speed = 0.85
        else:
            pitch_shift = 2
            speed = 1.0

        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=pitch_shift)
        y = librosa.effects.time_stretch(y, rate=speed)

        if not np.isfinite(y).all():
            return False

        sf.write(output_file, y, sr)
        return True

    except:
        return False