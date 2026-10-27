def preprocess_fma(X, feature_extractor):
    audio_arr = [entry["audio"] for entry in X]
    
    inputs = feature_extractor(
        audio_arr, 
        sampling_rate=16000, 
        return_attention_mask=True,
        padding=True
    )
    
    return inputs